"""The sentence patterns of a Spanish text: what text_patterns.py is for English, with the same kinds and the same functions.

    python scripts/text_patterns_es.py <set folder or .jsonl list>...     # the count of each pattern
"""

import re

from text_patterns import main, sentences

SAY = ("dijo|dije|dice|decía|preguntó|pregunté|respondió|respondí|contestó|contesté|exclamó|replicó|repuso|murmuró|añadió|gritó|repitió|"
       "susurró|continuó|prosiguió|observó|explicó|agregó|interrumpió|insistió|pensó|pensé|declaró|comentó|suspiró|balbuceó|indicó|afirmó")
TAGS = ("claro", "claro está", "por supuesto", "supongo", "creo", "creo yo", "me parece", "parece", "según parece", "al parecer", "digo yo", "ya sabes",
        "ya lo sabes", "ya ves", "la verdad", "de verdad", "en verdad", "después de todo", "al menos", "por lo menos", "en fin", "al fin", "por fin",
        "además", "también", "tampoco", "sin embargo", "por cierto", "desde luego", "sin duda", "quizá", "quizás", "tal vez", "acaso", "pues", "entonces",
        "dicen", "según dicen", "más o menos", "por ejemplo", "en realidad", "en cambio", "en general", "en teoría", "en la práctica", "a veces",
        "como siempre", "como sabes", "como ves", "como quien dice", "si quieres", "si acaso", "si es posible", "gracias", "muchas gracias", "imagino",
        "espero", "por ahora", "por suerte", "por desgracia", "otra vez", "de nuevo", "naturalmente", "seguramente", "probablemente", "ciertamente",
        "a decir verdad", "en el fondo", "por así decirlo", "te lo aseguro", "se lo aseguro", "te lo juro", "eso sí", "eso creo", "al final", "con todo",
        "a mi juicio", "a mi parecer", "de todos modos", "de todas formas", "en todo caso", "mejor dicho", "o casi", "o así", "nada más", "no más")
TITLES = ("señor|señora|señorita|señores|señoras|don \\w+|doña \\w+|doctor|doctora|profesor|profesora|maestro|maestra|capitán|coronel|general|padre|madre|"
          "papá|mamá|tío|tía|abuelo|abuela|hijo|hija|hijo mío|hija mía|hijos míos|amigo|amiga|amigo mío|amiga mía|amigos|amigos míos|querido|querida|"
          "mi amor|mujer|hombre|muchacho|muchacha|muchachos|chico|chica|chicos|niño|niña|niños|hermano|hermana|compañero|compañeros|caballero|"
          "caballeros|vecino|vecina|todos|por favor")
NOT_NAMES = "Dios|España|Madrid|América|Francia|París|México|Europa|Inglaterra|Italia|Roma|Londres"
MARKS = ("sin embargo|por supuesto|claro|claro está|creo|creo yo|supongo|por ejemplo|en realidad|en efecto|en cambio|quizá|quizás|tal vez|por tanto|"
         "por lo tanto|además|después de todo|al menos|por lo menos|por fin|al fin|también|parece|al parecer|es verdad|es cierto|sin duda|como sabes|"
         "a su vez|en resumen|en suma|por otra parte|por otro lado|por cierto|al contrario|es decir|o sea|como siempre|a veces|sobre todo|"
         "que|quien|quienes|cuyo|cuya|donde|cuando|si|como|con|sin|a pesar de|en lugar de|siendo|una vez|aunque|no|entonces|pues|en fin|en general|"
         "desde luego|naturalmente|por desgracia|por suerte")
WH = {"qué", "quién", "quiénes", "cuándo", "dónde", "cómo", "cuál", "cuáles", "cuánto", "cuánta", "cuántos", "cuántas", "adónde"}
WEAK = {"y", "pero", "entonces", "pues", "o", "a", "de", "en", "por", "para", "con", "desde", "hasta", "sobre"}
WORD = re.compile(r"[\w'’-]+")
_tags = "|".join(sorted(map(re.escape, TAGS), key=len, reverse=True))
END_TAG = re.compile(rf"\w[\w'\s,-]*[\w'],\s(?P<tag>{_tags})[.!]$", re.I)
QUESTION_TAG = re.compile(r",\s¿(?:no|sí|verdad|no es verdad|no es cierto|cierto|eh|vale|de acuerdo|sabes|no crees|no cree usted|no te parece|no le parece|"
                          r"ves|entiendes|comprendes|me oyes|quieres|bueno)\?$", re.I)
ADDRESS = re.compile(rf",\s(?:(?i:(?:{TITLES})(?:,\s(?:{TITLES}))?)|(?:don|doña|señor|señora|tío|tía)\s[A-ZÁÉÍÓÚÑ]\w+|(?!(?:{NOT_NAMES})\b)[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)[.!?]$")
ASIDE = re.compile(rf"\w,\s(?:{MARKS})\b[^,.;:!?\"]{{0,60}},\s\w|\w,\s(?:un|una|el|la|los|las|mi|su|nuestro|nuestra)\s[^,.;:!?\"]{{3,50}},\s(?!(?:y|e|o|u)\b)\w|"
                   r"\w\s?—\s?[^—.!?\"]{3,70}\s?—\s?\w|\w\s\([^()]{3,70}\)\s?[\w,]", re.I)
SAID = rf"(?:{SAY})\b"
QUOTE_MIDDLE = re.compile(rf"\"[^\"]+\",?\s(?:me |le |les |nos |se )?{SAID}(?:\s[\wáéíóúñ']+){{0,6}}[,.:]\s\"[^\"]+\"", re.I)
QUOTE_END = re.compile(rf"\"[^\"]+\",?\s(?:me |le |les |nos |se )?{SAID}(?:[,\s]+[\wáéíóúñ']+){{0,8}}\.$", re.I)
_item = r"[\w'-]+(?:\s[\w'-]+){0,3}"
LIST = re.compile(rf"(?:^|[\s\"¿¡])(?:{_item},\s){{1,4}}(?:{_item}\s)(?:y|e|o|u)\s(?!(?:yo|él|ella|ellos|usted|no|entonces|luego)\b)[\w'-]+(?:\s[\w'-]+){{0,3}}[.,;:!?\"]", re.I)
CONTRAST = re.compile(r"\bno\s[^.;:!?\"]{2,60}[,;]?\s\bsino\b|,\s(?:y\s)?no\s[^,.;:!?\"]{2,50}[.!]|\ben (?:lugar|vez) de\b|\bmás bien\b|\bno solo\b", re.I)


def tag(text: str) -> str | None:
    """The tag at the end of a sentence ("por supuesto"), in lower case."""
    found = END_TAG.search(text)
    return found and found["tag"].lower()


def patterns(text: str) -> set[str]:
    text = text.strip().translate(str.maketrans("“”«»", '""""'))
    parts, out = sentences(text), set()
    for s in parts:
        words = WORD.findall(s)
        if s.endswith("?"):
            asked = [w.lower() for w in WORD.findall(s[s.rfind("¿") + 1 :])]
            while len(asked) > 1 and asked[0] in WEAK:
                asked = asked[1:]
            if QUESTION_TAG.search(s):
                out.add("tag question")
            elif len(asked) <= 2 and len(words) <= 2:
                out.add("question of one or two words")
            elif asked:
                out.add("wh- question" if asked[0] in WH else "yes/no question")
        if tag(s):
            out.add("tag at the end")
        elif len(words) > 2 and ADDRESS.search(s):
            out.add("name, title or please at the end")
        if LIST.search(s):
            out.add("list of 3 to 5")
        elif ASIDE.search(s):
            out.add("aside")
        if CONTRAST.search(s):
            out.add("contrast")
        if re.search(r"[^\d\s][:;]\s", s):
            out.add("colon or semicolon")
    if QUOTE_MIDDLE.search(text):
        out.add("quote, speaker in the middle")
    elif QUOTE_END.search(text):
        out.add("quote, speaker at the end")
    if len(WORD.findall(text)) <= 4:
        out.add("1 to 4 words")
    if 2 <= len(parts) <= 3:
        out.add("two or three sentences")
    return out


if __name__ == "__main__":
    main(patterns, tag)
