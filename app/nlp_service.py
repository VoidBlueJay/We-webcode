"""NER (DeepPavlov) -> сведение имён -> граф. Режимы NLP_MODE: deeppavlov, mock, broken."""
import os
import re
import threading
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, List, Optional, Tuple

try:
    import pymorphy3

    _morph = pymorphy3.MorphAnalyzer()
except Exception:
    _morph = None

BATCH_SIZE = int(os.getenv("NER_BATCH_SIZE", "16"))
MAX_SENTENCE_CHARS = 400
SENTENCES_PER_BLOCK = 5


class ModelUnavailableError(RuntimeError):
    """Модель не загрузилась или упала при инференсе -> HTTP 503."""


def split_text_with_offsets(text: str):
    sentences = []
    pattern = re.compile(r".+?(?:[.!?…]+[»”’\"')\]]*(?=\s+(?![—–-])|$)|$)", re.DOTALL)

    for match in pattern.finditer(text):
        raw_sentence = match.group(0)
        left_trim = len(raw_sentence) - len(raw_sentence.lstrip())
        sentence = raw_sentence.strip()
        if not sentence:
            continue

        start = match.start() + left_trim
        end = start + len(sentence)
        sentences.append({"text": sentence, "start": start, "end": end})

    return sentences


def split_long_sentences(records: List[Dict], limit: int = MAX_SENTENCE_CHARS) -> List[Dict]:
    out: List[Dict] = []
    for rec in records:
        s, base = rec["text"], rec["start"]
        if len(s) <= limit:
            out.append(rec)
            continue
        pos = 0
        while pos < len(s):
            end = min(pos + limit, len(s))
            if end < len(s):
                space = s.rfind(" ", pos, end)
                if space > pos:
                    end = space
            piece = s[pos:end]
            stripped = piece.strip()
            if stripped:
                lead = len(piece) - len(piece.lstrip())
                out.append({"text": stripped, "start": base + pos + lead, "end": base + pos + lead + len(stripped)})
            pos = end
    return out


def normalize_tag(tag):
    tag = str(tag).strip()
    if tag.upper() in {"O", "", "NONE"}:
        return "O", None

    if "-" in tag:
        prefix, entity_type = tag.split("-", 1)
        prefix = prefix.upper()
        entity_type = entity_type.upper()
        if prefix not in {"B", "I"}:
            prefix = "B"
        return prefix, entity_type

    return "B", tag.upper()


def align_tokens_to_sentence(tokens, sentence):
    spans = []
    cursor = 0

    for token in tokens:
        token = str(token)
        search_token = token
        for prefix in ("##", "▁", "Ġ"):
            if search_token.startswith(prefix):
                search_token = search_token[len(prefix):]

        if not search_token or search_token in {"[CLS]", "[SEP]", "[PAD]"}:
            spans.append(None)
            continue

        match = re.search(re.escape(search_token), sentence[cursor:], flags=re.IGNORECASE)
        if match is None:
            match = re.search(re.escape(search_token), sentence, flags=re.IGNORECASE)
            if match is None:
                spans.append(None)
                continue
            token_start, token_end = match.start(), match.end()
            spans.append((token_start, token_end))
            cursor = max(cursor, token_end)
        else:
            token_start = cursor + match.start()
            token_end = cursor + match.end()
            spans.append((token_start, token_end))
            cursor = token_end

    return spans


def entities_from_tokens(tokens, tags, sentence, sentence_start, sentence_index):
    token_spans = align_tokens_to_sentence(tokens, sentence)
    found = []
    current_indices = []
    current_type = None

    def flush_current():
        nonlocal current_indices, current_type

        if not current_indices or current_type is None:
            current_indices = []
            current_type = None
            return

        valid_spans = [
            token_spans[i] for i in current_indices
            if i < len(token_spans) and token_spans[i] is not None
        ]

        if valid_spans:
            local_start = min(span[0] for span in valid_spans)
            local_end = max(span[1] for span in valid_spans)
            absolute_start = sentence_start + local_start
            absolute_end = sentence_start + local_end
            entity_text = sentence[local_start:local_end]
        else:
            entity_text = " ".join(str(tokens[i]) for i in current_indices)
            absolute_start = None
            absolute_end = None

        found.append({
            "text": entity_text,
            "type": current_type,
            "start": absolute_start,
            "end": absolute_end,
            "sentence_index": sentence_index,
        })
        current_indices = []
        current_type = None

    for i, tag in enumerate(tags):
        prefix, entity_type = normalize_tag(tag)

        if prefix == "O":
            flush_current()
        elif prefix == "B" or current_type != entity_type:
            flush_current()
            current_type = entity_type
            current_indices = [i]
        else:
            current_indices.append(i)

    flush_current()
    return found


def unpack_model_output(output, expected_batch_size):
    if not isinstance(output, (tuple, list)) or len(output) < 2:
        raise ValueError("Неожиданный формат ответа модели: ожидались tokens_batch и tags_batch.")

    tokens_batch, tags_batch = output[0], output[1]
    if len(tokens_batch) != expected_batch_size or len(tags_batch) != expected_batch_size:
        raise ValueError("Количество результатов модели не совпадает с количеством предложений в батче.")

    return tokens_batch, tags_batch


# Словарь уменьшительных, ласкательных и вариантных форм (ключ и значение без «ё»).
# Хранится сгруппированным по полному имени, затем разворачивается в плоский словарь DIMINUTIVES.
_DIMINUTIVES_BY_CANONICAL = {
    # === Мужские имена ===
    "абрам": ("абраша", "абрамка", "авраам"),
    "александр": (
        "саша", "сашенька", "сашка", "сашуля", "сашуня", "сашок", "санек", "саня", "санька",
        "санечка", "шура", "шурик", "шурка", "алексаша", "алексашка",
    ),
    "алексей": (
        "алеша", "алешенька", "алешка", "алеха", "леша", "лешенька", "лешка", "леха",
        "алексейка", "алексеюшка",
    ),
    "анатолий": ("толя", "толик", "толенька", "толька", "толян", "толюся"),
    "андрей": ("андрюша", "андрюшенька", "андрюшка", "андрюха", "андрейка", "андрейчик"),
    "антон": ("антоша", "антошенька", "антошка", "антоха", "тоша", "антоний"),
    "аркадий": ("аркаша", "аркашенька", "аркашка", "аркадик"),
    "арсений": ("сеня", "сенечка", "сенька", "арсюша", "арсен", "арсенька"),
    "артем": ("тема", "темочка", "темка", "артемка", "артемушка", "артемий"),
    "артур": ("артурчик", "артурик"),
    "афанасий": ("афоня", "афонька", "афанасьюшка", "афонечка"),
    "богдан": ("богдаша", "богданка", "бодя"),
    "борис": ("боря", "боренька", "борка", "борька", "борюша", "борюсик", "бориска"),
    "вадим": ("вадик", "вадимка", "вадимушка", "вадя"),
    "валентин": ("валя", "валюша", "валентинчик", "валик"),
    "валерий": ("валера", "валерик", "валерочка", "валерка"),
    "василий": ("вася", "васенька", "васька", "васюта", "васюша", "васюня", "васек", "василь"),
    "вениамин": ("веня", "венечка", "венька", "венюша"),
    "виктор": ("витя", "витенька", "витька", "витек", "витюша", "викторка"),
    "виталий": ("виталик", "виталя", "витася", "виталька"),
    "владимир": ("володя", "володенька", "володька", "володюшка", "вова", "вовочка", "вовка", "вован"),
    "владислав": ("влад", "владик", "владичек", "владька"),
    "всеволод": ("сева", "севочка", "севка", "всеволодка"),
    "вячеслав": ("славик", "славочка", "славка", "вячик"),
    "гавриил": ("гаврила", "гаврилка", "гаврик", "гаврюша", "гаврюшка"),
    "геннадий": ("гена", "геночка", "генка", "генчик", "генуля"),
    "георгий": ("гоша", "гошенька", "гошка", "жора", "жорик", "жорка", "жорж"),
    "герасим": ("герасимка", "герасимушка"),
    "герман": ("гера", "герочка", "германчик"),
    "глеб": ("глебка", "глебушка", "глебчик"),
    "григорий": ("гриша", "гришенька", "гришка", "гриня", "гринька", "гришуня", "гришутка", "гришаня"),
    "давид": ("давидка", "давыд", "давыдка", "додик"),
    "даниил": ("даня", "данечка", "данька", "данила", "данил", "данилка", "данилушка"),
    "демьян": ("дема", "демка", "демьянка"),
    "денис": ("дениска", "денчик", "деня", "денисушка"),
    "дмитрий": (
        "дима", "димочка", "димка", "димушка", "димасик", "митя", "митенька", "митька",
        "митюха", "митюша", "митяй",
    ),
    "евгений": ("женя", "женечка", "женька", "жека", "женюра"),
    "егор": ("егорушка", "егорка", "егорий", "горик"),
    "емельян": ("емеля", "емелька", "емелюшка"),
    "ефим": ("фима", "фимочка", "фимка", "ефимка", "ефимушка"),
    "захар": ("захарка", "захарушка", "захарий"),
    "иван": (
        "ваня", "ванечка", "ванька", "ванюша", "ванюшка", "ванюха", "иванушка", "иванка",
        "ивашка", "ванек", "иоанн",
    ),
    "игнатий": ("игнат", "игнатка", "игнаша", "игнашка"),
    "игорь": ("игорек", "игорюша", "игоша", "игореша"),
    "илларион": ("ларион", "ларя", "иларион"),
    "илья": ("илюша", "илюшенька", "илюшка", "илюха", "илька", "илейка"),
    "иннокентий": ("кеша", "кешенька", "кешка"),
    "иосиф": ("осип", "ося", "оська", "еся", "иоська"),
    "ипполит": ("ипполитка", "ипполитушка"),
    "кирилл": ("кирюша", "кирюшенька", "кирюшка", "кирюха", "киря"),
    "клим": ("климушка", "климка", "климентий", "климент"),
    "кондрат": ("кондратий", "кондраша", "кондрашка"),
    "константин": ("костя", "костенька", "костька", "костюша", "костяша", "костюха"),
    "корней": ("корнейка", "корнюша", "корнилий"),
    "кузьма": ("кузя", "кузенька", "кузька", "козьма"),
    "лаврентий": ("лавруша", "лаврик", "лавр"),
    "лев": ("лева", "левочка", "левка", "левушка"),
    "леонид": ("леня", "ленечка", "ленька", "ленюша"),
    "лука": ("лукаша", "лукашка", "луканя"),
    "макар": ("макарка", "макарушка", "макаша"),
    "максим": ("макс", "максимка", "максимушка", "максик"),
    "марк": ("маркуша", "марчик", "марик"),
    "матвей": ("матвейка", "матюша", "матюха", "мотя"),
    "мирон": ("мироша", "миронка", "мирошка"),
    "митрофан": ("митроша", "митрофанушка", "митрошка"),
    "михаил": (
        "миша", "мишенька", "мишка", "мишутка", "мишук", "миха", "михась", "михайло",
        "михайла", "миня", "минька",
    ),
    "назар": ("назарка", "назарушка"),
    "наум": ("наумка", "наумушка"),
    "никита": ("никитка", "никитушка", "никитос", "никиша"),
    "никифор": ("никифорка", "никеша"),
    "николай": (
        "коля", "коленька", "колька", "колюня", "колюша", "колян", "николенька",
        "николка", "николаша", "николашка", "никола",
    ),
    "олег": ("олежка", "олежек", "олегушка"),
    "павел": ("паша", "пашенька", "пашка", "павлик", "павлуша", "павлушка", "павлуха", "паня"),
    "пантелей": ("пантелеймон", "пантюша", "пантюха"),
    "петр": ("петя", "петенька", "петька", "петруша", "петруха", "петряй", "петюня", "петюнчик"),
    "платон": ("платоша", "платошка", "платошенька"),
    "порфирий": ("порфиша", "порфирка"),
    "потап": ("потапка", "потапушка"),
    "прокофий": ("прокоп", "проня", "пронька", "проша", "прошка"),
    "прохор": ("прохорка", "прохорушка"),
    "родион": ("родя", "роденька", "родька", "родик", "родиоша", "родюша"),
    "роман": ("рома", "ромочка", "ромка", "ромаша", "ромыч", "романка"),
    "ростислав": ("ростик", "ростя", "ростюша"),
    "руслан": ("русик", "русланчик", "руся"),
    "савелий": ("сава", "савка", "савва", "савушка", "савелька"),
    "самсон": ("самсонка", "самсонушка"),
    "святослав": ("святик", "святоша"),
    "семен": ("сема", "семочка", "семка", "семенушка", "симеон"),
    "серафим": ("серафимка",),
    "сергей": ("сережа", "сереженька", "сережка", "серж", "сергуня", "сергуша", "сергейка"),
    "спиридон": ("спиря", "спирька", "спиридонка"),
    "станислав": ("стас", "стасик", "стаська"),
    "степан": ("степа", "степочка", "степка", "степашка", "степушка", "стефан"),
    "тарас": ("тараска", "тарасик", "тарасушка"),
    "тимофей": ("тима", "тимочка", "тимка", "тимоша", "тимошка", "тимоха"),
    "тимур": ("тимурка", "тимурчик"),
    "тихон": ("тиша", "тишенька", "тишка", "тихонка"),
    "трофим": ("троша", "трошка", "трофимка"),
    "федор": ("федя", "феденька", "федька", "федюша", "федюня", "федорушка"),
    "федот": ("федотка", "федотушка"),
    "филипп": ("филя", "филенька", "филька", "филиппок", "филиппка"),
    "фома": ("фомка", "фомушка"),
    "харитон": ("харитоша", "харитонка"),
    "эдуард": ("эдик", "эдя", "эдичка"),
    "юрий": ("юра", "юрочка", "юрка", "юрасик", "юрчик", "юрик"),
    "яков": ("яша", "яшенька", "яшка", "яшутка"),
    "ярослав": ("ярик", "ярославчик", "яроша"),
    # === Женские имена ===
    "авдотья": ("дуня", "дунечка", "дунька", "дуняша", "дуняшка", "дуся", "дусенька"),
    "агафья": ("агаша", "агашенька", "агашка", "гаша"),
    "аглая": ("аглаюшка", "глая"),
    "аграфена": ("груша", "грушенька", "грушка", "груня", "груняша", "агриппина"),
    "аксинья": ("аксюша", "аксюта", "аксиньюшка", "ксюта"),
    "александра": ("шурочка",),
    "алена": ("аленка", "аленочка", "аленушка", "ленушка"),
    "алина": ("алинка", "алиночка", "алинушка"),
    "алиса": ("алиска", "алисочка", "алисонька"),
    "алла": ("аллочка", "алка", "аля", "аленька", "алюша"),
    "анастасия": ("настя", "настенька", "настька", "настюша", "настюшка", "настюха", "стася", "настасья"),
    "ангелина": ("геля", "гелечка", "лина", "линочка", "ангелинка"),
    "анжела": ("анжелка", "анжелочка"),
    "анна": (
        "аня", "анечка", "анька", "анюта", "анютка", "анюточка", "анюша", "аннушка",
        "нюра", "нюрочка", "нюрка", "нюша", "нюта", "нюточка",
    ),
    "антонина": ("тоня", "тонечка", "тонька", "тося", "тосенька"),
    "анфиса": ("анфиска", "анфисочка", "фиса"),
    "аполлинария": ("полечка", "полинушка"),
    "арина": ("аришка", "ариночка", "аринушка", "ариша"),
    "валентина": ("валюшка", "валюха", "валечка", "валька"),
    "валерия": ("лера", "лерочка", "лерка", "леруся"),
    "варвара": ("варя", "варенька", "варка", "варварушка", "варюша", "варюшка"),
    "василиса": ("василиска", "василисочка", "васена"),
    "вера": ("верочка", "верка", "веруня", "веруша", "веруся"),
    "вероника": ("ника", "никочка", "вероничка"),
    "виктория": ("вика", "викочка", "викуся", "викуля", "виктоша"),
    "галина": ("галя", "галочка", "галюня", "галюша", "галинка"),
    "глафира": ("глаша", "глашенька", "глашка", "глафирка"),
    "дарья": ("даша", "дашенька", "дашка", "дашуля", "дашутка", "дарьюшка", "дария"),
    "диана": ("дианка", "дианочка", "диша"),
    "евдокия": ("евдокийка", "евдоша"),
    "евгения": ("женюшка", "евгеша"),
    "екатерина": ("катя", "катенька", "катька", "катюша", "катюшка", "катюха", "катрин", "катерина", "катяша"),
    "елена": ("лена", "леночка", "ленка", "ленуся", "ленуля", "ленчик", "еленка"),
    "елизавета": ("лиза", "лизочка", "лизонька", "лизка", "лизавета", "лизуня", "лизуша"),
    "ефросинья": ("фрося", "фросенька", "фроська", "евфросиния"),
    "жанна": ("жанночка", "жанка"),
    "зинаида": ("зина", "зиночка", "зинка", "зинуля", "зинуша"),
    "зоя": ("зоенька", "зойка", "зоюшка"),
    "инна": ("инночка", "инка", "инуся", "инуля"),
    "ирина": ("ира", "ирочка", "ирка", "ириша", "иришка", "иринка", "ируся"),
    "карина": ("каринка", "кариночка", "кариша"),
    "кира": ("кирочка", "кируся"),
    "клавдия": ("клава", "клавочка", "клавка", "клаша", "клашенька"),
    "кристина": ("кристинка", "кристиночка", "кристюша"),
    "ксения": ("ксюша", "ксюшенька", "ксюшка", "ксюха", "ксенья", "кся"),
    "лариса": ("лара", "ларочка", "ларка", "лариска", "лора", "лорочка"),
    "лидия": ("лида", "лидочка", "лидка", "лидуся", "лидушка"),
    "лилия": ("лиля", "лилечка", "лилька", "лилюша"),
    "лукерья": ("луша", "лушенька", "лушка"),
    "любовь": ("люба", "любочка", "любка", "любаша", "любашка", "любушка"),
    "людмила": ("люда", "людочка", "людка", "люся", "люсенька", "люська", "мила", "милочка"),
    "маргарита": ("рита", "риточка", "ритка", "ритуля", "марго", "маргоша"),
    "марина": ("маринка", "мариночка", "мариша", "маришка", "маринушка"),
    "мария": (
        "маша", "машенька", "машка", "машутка", "машуня", "машуля", "маруся", "марусенька",
        "маруська", "маня", "манечка", "манька", "манюня", "манюша", "марья", "марьюшка",
        "марьица",
    ),
    "марфа": ("марфуша", "марфушенька", "марфутка", "марфенька", "марфочка"),
    "матрена": ("матреша", "матрешенька", "мотрюша"),
    "надежда": ("надя", "наденька", "надька", "надюша", "надюшка", "надюха"),
    "наталья": ("наташа", "наташенька", "наташка", "ната", "натка", "натуся", "натуля", "наталия", "натальюшка"),
    "нина": ("ниночка", "нинка", "нинуля", "нинуся"),
    "оксана": ("оксанка", "оксаночка", "ксана", "ксанка"),
    "ольга": ("оля", "олечка", "олька", "оленька", "олюшка", "олюня", "олюся"),
    "пелагея": ("палаша", "палашка", "пелагейка", "пелагуша"),
    "полина": ("полинка", "полиночка", "полюшка", "поля"),
    "прасковья": ("параша", "парашенька", "парашка", "прося"),
    "раиса": ("рая", "раечка", "райка", "раюша"),
    "римма": ("риммочка", "римка"),
    "светлана": ("света", "светочка", "светка", "светланка", "светуля", "светуся"),
    "серафима": ("симочка",),
    "софья": ("соня", "сонечка", "сонька", "сонюшка", "софа", "софочка", "софия"),
    "степанида": ("стеша", "стешенька", "стешка", "степанидка"),
    "таисия": ("тася", "тасенька", "таська", "тая", "таечка", "таисья"),
    "тамара": ("тома", "томочка", "томка", "тамарка", "тамарочка"),
    "татьяна": ("таня", "танечка", "танька", "танюша", "танюшка", "танюха", "татуся"),
    "ульяна": ("уля", "улечка", "улька", "ульяша", "ульянка", "ульяночка"),
    "фаина": ("фая", "фаечка", "фаинка"),
    "фекла": ("феклуша", "феклушка"),
    "феодосия": ("федосья", "феня", "фенечка", "фенька"),
    "юлия": ("юля", "юлечка", "юлька", "юляша", "юлюшка"),
    "яна": ("яночка", "янка", "януся"),
}

DIMINUTIVES: Dict[str, str] = {
    form: canon
    for canon, forms in _DIMINUTIVES_BY_CANONICAL.items()
    for form in forms
}

GIVEN_NAMES = set(_DIMINUTIVES_BY_CANONICAL) | {
    # Мужские имена без отдельных диминутивов (классика, святцы, современные)
    "август", "агафон", "адам", "акакий", "аким", "альберт", "амвросий", "амос", "ананий",
    "аникита", "антиох", "антип", "аполлон", "аристарх", "архип", "бенедикт", "болеслав",
    "бронислав", "варлам", "варфоломей", "венедикт", "викентий", "виссарион", "владлен",
    "галактион", "гордей", "гурий", "дамир", "добрыня", "дорофей", "евграф", "евдоким",
    "евлампий", "евсей", "евстафий", "евстигней", "елизар", "елисей", "еремей", "ермолай",
    "ефрем", "зиновий", "зосима", "иероним", "иона", "иродион", "исаак", "исай", "исидор",
    "казимир", "капитон", "карп", "касьян", "ким", "киприан", "кир", "косма", "куприян",
    "лазарь", "леон", "леонтий", "лукьян", "маврикий", "мануил", "маркел", "мартын",
    "мефодий", "мирослав", "модест", "моисей", "мстислав", "нестор", "никандр", "никанор",
    "никодим", "никон", "онуфрий", "орест", "паисий", "панкрат", "парамон", "парфен",
    "пахом", "пимен", "поликарп", "пуд", "радион", "радомир", "ренат", "роберт", "рудольф",
    "самуил", "севастьян", "северин", "селиван", "серапион", "сидор", "сильвестр", "соломон",
    "софроний", "спартак", "тихомир", "трифон", "устин", "фадей", "федосей", "федул",
    "феликс", "феофан", "феофил", "ферапонт", "филарет", "филимон", "фирс", "флор",
    "флорентий", "фотий", "фрол", "харлампий", "эмиль", "эраст", "эрнест", "ювеналий",
    "юлиан", "юлий", "яромир",
    # Женские имена без отдельных диминутивов (классика, современные)
    "августа", "аврора", "агата", "ада", "аделаида", "алевтина", "анжелика", "ариадна",
    "белла", "богдана", "бронислава", "васса", "венера", "виолетта", "вита", "владислава",
    "гелена", "дарина", "доминика", "ева", "евлампия", "евпраксия", "есения", "злата",
    "ида", "изабелла", "изольда", "илона", "инга", "инесса", "ия", "калерия", "камилла",
    "капитолина", "клара", "конкордия", "лада", "лиана", "лиона", "лолита", "любава",
    "майя", "маланья", "марианна", "марта", "меланья", "милана", "милена", "мирослава",
    "муза", "нелли", "нинель", "нонна", "олеся", "олимпиада", "паллада", "поликсенья",
    "пульхерия", "рада", "регина", "рината", "рогнеда", "роза", "розалия", "ростислава",
    "руфина", "снежана", "станислава", "стелла", "сусанна", "устинья", "христина",
    "эвелина", "элина", "элла", "эльвира", "эмилия", "эмма", "юлиана", "юстина", "ядвига",
    "ярослава",
}

TITLES = {
    # Титулы и сословия
    "князь", "княжна", "княгиня", "граф", "графиня", "барон", "баронесса", "герцог",
    "герцогиня", "маркиз", "маркиза", "виконт", "лорд", "леди", "сэр", "царь", "царица",
    "царевич", "царевна", "император", "императрица", "король", "королева", "принц",
    "принцесса", "государь", "государыня", "барин", "барыня", "барышня", "помещик",
    # Обращения (русские и переводные)
    "господин", "госпожа", "сударь", "сударыня", "товарищ", "гражданин", "гражданка",
    "мистер", "миссис", "мисс", "мадам", "мадемуазель", "мсье", "месье", "дон", "донья",
    "сеньор", "сеньора", "синьор", "синьора", "пан", "пани", "герр", "фрау", "фройляйн",
    # Профессии, чины и звания
    "доктор", "профессор", "академик", "инженер", "адвокат", "судья", "инспектор",
    "комиссар", "детектив", "шериф", "капитан", "майор", "полковник", "подполковник",
    "генерал", "адмирал", "лейтенант", "поручик", "подпоручик", "ротмистр",
    "штабс-капитан", "прапорщик", "сержант", "ефрейтор", "корнет", "маршал", "фельдмаршал",
    # Родственные и духовные обращения перед именем
    "дядя", "дядюшка", "тетя", "тетушка", "дед", "дедушка", "бабушка", "батюшка", "матушка",
    "отец", "мать", "брат", "сестра", "святой", "преподобный", "епископ", "патер", "аббат",
}

PATRONYMIC_RE = re.compile(r"(ович|евич|ьич|еич|аич|мич|кич|тич|трич|ввич|ыч|овна|евна|ьевна|ична|инична)$")
INITIAL_RE = re.compile(r"^[А-ЯЁ][а-яё]?\.$")
EDGE_CHARS = " \t\r\n.,;:!?…«»“”„\"'()[]{}—–-"


def _norm_yo(word: str) -> str:
    return word.replace("ё", "е")


def clean_mentions(raw: List[Dict]) -> List[Dict]:
    out = []
    for m in raw:
        words = m["text"].split()
        if not words or all(INITIAL_RE.match(w) for w in words):
            continue
        lead = len(m["text"]) - len(m["text"].lstrip(EDGE_CHARS))
        trail = len(m["text"]) - len(m["text"].rstrip(EDGE_CHARS))
        core = m["text"][lead:len(m["text"]) - trail]
        if not core or not any(w[0].isupper() for w in core.split()):
            continue
        out.append({"text": core, "start": m["start"] + lead, "end": m["end"] - trail})
    return out


def _lemma(word: str) -> str:
    word = word.lower()
    if _morph is None:
        return word
    try:
        parses = _morph.parse(word)
        for p in parses:
            if {"Name", "Surn", "Patr"} & set(p.tag.grammemes):
                return p.normal_form
        for p in parses:
            if p.tag.POS == "NOUN":
                return p.normal_form
        return word
    except Exception:
        return word


def _token_class(token: str) -> str:
    norm = _norm_yo(token)
    if norm in GIVEN_NAMES:
        return "name"
    if PATRONYMIC_RE.search(norm):
        return "patr"
    if _morph is not None:
        try:
            for p in _morph.parse(token):
                if "Name" in p.tag.grammemes and p.score >= 0.4:
                    return "name"
        except Exception:
            pass
    return "other"


def _parse_mention(text: str) -> Optional[Dict]:
    pairs = []
    for w in text.split():
        if INITIAL_RE.match(w):
            continue
        clean = re.sub(r"[^А-Яа-яЁёA-Za-z-]", "", w).strip("-")
        if len(clean) >= 2:
            pairs.append((clean.lower(), _lemma(clean)))
    kept = [(c, l) for c, l in pairs if _norm_yo(l) not in TITLES and _norm_yo(c) not in TITLES] or pairs
    if not kept:
        return None
    display = tuple(l for _, l in kept)
    surface = tuple(c for c, _ in kept)
    keys = [DIMINUTIVES.get(_norm_yo(l), _norm_yo(l)) for l in display]
    return {"display": display, "surface": surface, "sig": frozenset(keys)}


def _classes(tokens) -> Dict[str, set]:
    out: Dict[str, set] = {"name": set(), "patr": set(), "other": set()}
    for t in tokens:
        out[_token_class(t)].add(t)
    return out


def _compatible(sig, cluster_tokens) -> bool:
    if not (sig & cluster_tokens):
        return False
    a, b = _classes(sig), _classes(cluster_tokens)
    for cls in ("name", "patr", "other"):
        if a[cls] and b[cls] and not (a[cls] & b[cls]):
            return False
    return True


def _title_case(tokens) -> str:
    return " ".join("-".join(p.capitalize() for p in t.split("-")) for t in tokens)


def resolve_aliases(raw_mentions: List[Dict]) -> List[Dict]:
    parsed = []
    for m in raw_mentions:
        info = _parse_mention(m["text"])
        if info:
            parsed.append({**m, **info})

    groups: Dict[frozenset, List[Dict]] = defaultdict(list)
    for m in parsed:
        groups[m["sig"]].append(m)

    ordered = sorted(groups, key=lambda s: (len(s), len(groups[s])), reverse=True)
    clusters: List[Dict] = []
    for sig in ordered:
        candidates = [c for c in clusters if _compatible(sig, c["tokens"])]
        if candidates:
            best = max(candidates, key=lambda c: (sig <= c["tokens"], len(c["mentions"])))
            best["tokens"] |= sig
            best["sigs"].append(sig)
            best["mentions"].extend(groups[sig])
        else:
            clusters.append({"tokens": set(sig), "sigs": [sig], "mentions": list(groups[sig])})

    characters = []
    for cl in clusters:
        longest = max(len(s) for s in cl["sigs"])
        forms = Counter(m["display"] for m in cl["mentions"] if len(m["sig"]) == longest)
        surfaces = {m["surface"] for m in cl["mentions"]}
        ranked = [f for f, _ in forms.most_common()]
        canonical = _title_case(next((f for f in ranked if f in surfaces), ranked[0]))
        mentions = sorted(
            ({"text": m["text"], "start": m["start"], "end": m["end"]} for m in cl["mentions"]),
            key=lambda m: m["start"],
        )
        characters.append({"canonical_name": canonical, "mentions": mentions, "count": len(mentions)})

    characters.sort(key=lambda c: c["count"], reverse=True)
    for i, ch in enumerate(characters, start=1):
        ch["id"] = f"c{i}"
    return characters


def build_graph(text: str, characters: List[Dict], sentence_starts: List[int]) -> Dict:
    para_starts = [m.start() for m in re.finditer(r"[^\n]+", text) if m.group(0).strip()]
    use_paragraphs = len(para_starts) > 1

    def block_of(pos: int) -> int:
        if use_paragraphs:
            return bisect_right(para_starts, pos)
        return max(bisect_right(sentence_starts, pos) - 1, 0) // SENTENCES_PER_BLOCK

    blocks: Dict[int, set] = defaultdict(set)
    for ch in characters:
        for m in ch["mentions"]:
            blocks[block_of(m["start"])].add(ch["id"])

    weights: Dict[Tuple[str, str], int] = defaultdict(int)
    for present in blocks.values():
        for a, b in combinations(sorted(present), 2):
            weights[(a, b)] += 1

    nodes = [{"id": c["id"], "label": c["canonical_name"], "value": c["count"]} for c in characters]
    edges = [{"from": a, "to": b, "value": w} for (a, b), w in weights.items()]
    edges.sort(key=lambda e: e["value"], reverse=True)
    return {"nodes": nodes, "edges": edges}


_MOCK_WORD = re.compile(r"[А-ЯЁ][а-яё]+(?:[ ][А-ЯЁ][а-яё]+){0,2}")


class CharacterExtractor:
    def __init__(self):
        self.mode = os.getenv("NLP_MODE", "deeppavlov").lower()
        self.model = None
        self.load_error: Optional[str] = None
        self._lock = threading.Lock()
        if self.mode == "deeppavlov":
            try:
                from deeppavlov import build_model

                install = os.getenv("DP_INSTALL", "0") == "1"
                self.model = build_model("ner_rus_bert", download=True, install=install)
            except Exception as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"

    @property
    def ready(self) -> bool:
        return self.mode == "mock" or (self.mode == "deeppavlov" and self.model is not None)

    @property
    def model_name(self) -> str:
        return "mock-heuristic (dev)" if self.mode == "mock" else "DeepPavlov ner_rus_bert"

    def _per_mentions_model(self, records: List[Dict]) -> List[Dict]:
        mentions: List[Dict] = []
        try:
            with self._lock:
                for b in range(0, len(records), BATCH_SIZE):
                    batch = records[b:b + BATCH_SIZE]
                    output = self.model([r["text"] for r in batch])
                    tokens_batch, tags_batch = unpack_model_output(output, len(batch))
                    for i, (tokens, tags) in enumerate(zip(tokens_batch, tags_batch)):
                        rec = batch[i]
                        for ent in entities_from_tokens(tokens, tags, rec["text"], rec["start"], b + i):
                            if ent["type"] == "PER" and ent["start"] is not None and len(ent["text"]) <= 60:
                                mentions.append({"text": ent["text"], "start": ent["start"], "end": ent["end"]})
        except Exception as exc:
            raise ModelUnavailableError(f"Ошибка при работе модели: {exc}") from exc
        return mentions

    def _per_mentions_mock(self, records: List[Dict]) -> List[Dict]:
        known = set(DIMINUTIVES) | GIVEN_NAMES
        mentions: List[Dict] = []
        for rec in records:
            for m in _MOCK_WORD.finditer(rec["text"]):
                first = _norm_yo(m.group(0).split()[0].lower())
                if m.start() == 0 and first not in known:
                    continue
                mentions.append({"text": m.group(0), "start": rec["start"] + m.start(), "end": rec["start"] + m.end()})
        return mentions

    def analyze(self, text: str, min_mentions: int = 1, max_characters: int = 60) -> Dict:
        if self.mode == "broken":
            raise ModelUnavailableError("Имитация недоступности NLP-модели (NLP_MODE=broken).")
        if not self.ready:
            raise ModelUnavailableError(f"Модель DeepPavlov не загружена: {self.load_error or 'неизвестная причина'}")

        records = split_long_sentences(split_text_with_offsets(text))
        raw = clean_mentions(
            self._per_mentions_mock(records) if self.mode == "mock" else self._per_mentions_model(records)
        )

        characters = [c for c in resolve_aliases(raw) if c["count"] >= min_mentions][:max_characters]
        for i, ch in enumerate(characters, start=1):
            ch["id"] = f"c{i}"

        graph = build_graph(text, characters, [r["start"] for r in records])
        return {
            "characters": characters,
            "graph": graph,
            "model_used": self.model_name,
            "text_length": len(text),
            "sentence_count": len(records),
            "note": "Местоимения («он», «она») и прозвища не склеиваются; однофамильцы могут слиться в один узел.",
        }


def extract_characters(text: str) -> Dict:
    return get_extractor().analyze(text)


_extractor: Optional[CharacterExtractor] = None


def get_extractor() -> CharacterExtractor:
    global _extractor
    if _extractor is None:
        _extractor = CharacterExtractor()
    return _extractor
