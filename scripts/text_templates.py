"""Template sentences for the training text (issue #3): numbers, units, dates, versions, code names,
file paths, math in words and short headings. `templates(rng)` gives the same list for the same seed.

Most code names and paths are in the words that a chapter's `say` text uses ("index dot t s"), because
aula reads `say` text as it is. Some are as written ("config.json"); the Whisper screen of the
pipeline refuses the ones that Kokoro reads badly.
"""

import random

NOUNS = [
    "file", "frame", "request", "row", "chapter", "batch", "clip", "test", "image", "layer", "user", "packet",
    "sample", "shard", "token", "worker", "node", "page", "cue", "step", "commit", "branch", "column", "query",
    "server", "model", "voice", "track", "window", "buffer", "thread", "process", "key", "record", "slide",
]
PLURAL = {"process": "processes", "batch": "batches", "key": "keys", "query": "queries"}
UNITS = [
    ("byte", "bytes"), ("kilobyte", "kilobytes"), ("megabyte", "megabytes"), ("gigabyte", "gigabytes"),
    ("terabyte", "terabytes"), ("millisecond", "milliseconds"), ("second", "seconds"), ("minute", "minutes"),
    ("hour", "hours"), ("day", "days"), ("week", "weeks"), ("metre", "metres"), ("kilometre", "kilometres"),
    ("centimetre", "centimetres"), ("millimetre", "millimetres"), ("gram", "grams"), ("kilogram", "kilograms"),
    ("litre", "litres"), ("hertz", "hertz"), ("kilohertz", "kilohertz"), ("volt", "volts"), ("watt", "watts"),
    ("joule", "joules"), ("newton", "newtons"), ("degree", "degrees"), ("pixel", "pixels"), ("frame", "frames"),
    ("sample", "samples"), ("token", "tokens"), ("step", "steps"), ("epoch", "epochs"), ("core", "cores"),
    ("percent", "percent"), ("dollar", "dollars"), ("euro", "euros"), ("pound", "pounds"),
]
SYMBOL_UNITS = ["MB", "GB", "KB", "ms", "kHz", "Hz", "km", "kg", "cm", "mm", "°C", "%", "fps", "px", "W", "V"]
MONTHS = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December",
]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TOOLS = [
    "Node", "Node.js", "Deno", "Bun", "npm", "pnpm", "uv", "pip", "cargo", "rustc", "esbuild", "Vite", "webpack",
    "TypeScript", "JavaScript", "Python", "Rust", "Go", "Kotlin", "Swift", "WebAssembly", "WebGPU", "WebGL",
    "ONNX Runtime", "PyTorch", "NumPy", "SciPy", "pandas", "Jupyter", "Docker", "Kubernetes", "nginx", "Redis",
    "PostgreSQL", "SQLite", "MySQL", "GitHub", "GitLab", "Git", "Chrome", "Firefox", "Safari", "Linux", "macOS",
    "Windows", "Ubuntu", "Android", "iOS", "FFmpeg", "Lottie", "lottie-web", "Manim", "LaTeX", "Markdown",
    "JSON", "YAML", "TOML", "CSV", "Parquet", "HTTP", "HTTPS", "WebSocket", "REST", "GraphQL", "CUDA", "MLX",
    "Vitest", "pytest", "Playwright", "ESLint", "Prettier", "Ruff", "Clippy", "React", "Svelte", "Vue",
    "Tailwind", "Kokoro", "Whisper", "eSpeak", "Hugging Face", "Colab", "RunPod", "VS Code", "Vim", "Emacs",
]
VERBS = [
    ("read", "reads"), ("write", "writes"), ("parse", "parses"), ("render", "renders"), ("load", "loads"),
    ("save", "saves"), ("build", "builds"), ("check", "checks"), ("send", "sends"), ("make", "makes"),
    ("split", "splits"), ("join", "joins"), ("sort", "sorts"), ("draw", "draws"), ("play", "plays"),
    ("speak", "speaks"), ("count", "counts"), ("find", "finds"), ("open", "opens"), ("close", "closes"),
    ("start", "starts"), ("stop", "stops"), ("export", "exports"), ("import", "imports"), ("print", "prints"),
]
WORDS = [
    "read", "write", "parse", "render", "load", "save", "build", "check", "send", "make", "split", "join", "sort",
    "draw", "play", "speak", "count", "find", "open", "close", "start", "stop", "get", "set", "update", "create",
    "delete", "move", "copy", "merge", "frame", "chapter", "row", "cue", "word", "time", "audio", "token", "file",
    "path", "name", "size", "color", "layer", "node", "tree", "shape", "text", "voice", "batch", "clip", "user",
    "config", "state", "cache", "event", "handler", "item", "list", "index", "value", "result", "error", "limit",
]
EXTENSIONS = [
    ("ts", "t s"), ("js", "j s"), ("json", "json"), ("rs", "r s"), ("py", "pie"), ("md", "m d"),
    ("toml", "toml"), ("yaml", "yaml"), ("html", "h t m l"), ("css", "c s s"), ("txt", "text"),
    ("wav", "wav"), ("png", "p n g"), ("svg", "s v g"), ("onnx", "onnx"), ("lock", "lock"), ("csv", "c s v"),
]
FOLDERS = [
    "src", "docs", "tests", "scripts", "packages", "crates", "data", "build", "dist", "public", "assets",
    "examples", "projects", "lib", "bin", "config", "models", "runs", "exports", "node_modules",
]
HEADINGS = [
    "Introduction", "Overview", "Summary", "Next steps", "Why it matters", "How it works", "The idea",
    "A first example", "A second example", "The setup", "The result", "What changes", "What stays the same",
    "The problem", "The solution", "Limits", "Questions", "Recap", "In practice", "The rules", "Words and times",
    "From text to sound", "The data", "The model", "Training", "Testing", "The last step", "Before we start",
    "Units", "Shapes", "Colours", "Numbers", "Fractions", "Vectors", "Matrices", "Graphs", "Functions", "Limits",
    "Derivatives", "Integrals", "Probability", "Waves", "Forces", "Energy", "Light", "Sound", "Memory", "Files",
    "Networks", "Servers", "Errors", "Logs", "Tests", "Releases", "Costs", "Speed", "Size", "Quality",
    "A short history", "The big picture", "One more thing", "Try it yourself", "Common mistakes", "A closer look",
]
HEADING_TOPICS = [
    "the cache", "the clock", "the grid", "the browser", "the engine", "the server", "the network", "a circle",
    "a square", "a triangle", "the slope", "the area", "the curve", "the sum", "the average", "the error",
    "the build", "the tests", "the voice", "the frame", "the timeline", "the release", "the budget", "the data",
    "the queue", "the stack", "the heap", "the tree", "the graph", "the key", "the signal", "the filter",
    "the model", "the loss", "the gradient", "the shard", "the batch", "the pipeline", "the layout", "the font",
]
MATH_TERMS = [
    "x", "y", "z", "n", "k", "t", "a", "b", "c", "f of x", "g of t", "p", "q", "r", "theta", "alpha", "lambda",
    "sigma", "mu", "pi",
]
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twelve", "a half"]


def plural(noun: str) -> str:
    return PLURAL.get(noun, noun + "s")


def number(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.3:
        return str(rng.randint(2, 99))
    if kind < 0.5:
        return str(rng.randint(100, 999))
    if kind < 0.65:
        return f"{rng.randint(1, 99)},{rng.randint(0, 999):03d}"
    if kind < 0.8:
        return f"{rng.randint(0, 99)}.{rng.randint(1, 99)}"
    if kind < 0.9:
        return str(rng.choice([128, 256, 300, 510, 512, 600, 1024, 1200, 2048, 4096, 8080, 24000, 44100, 48000]))
    return f"{rng.randint(1, 999)} {rng.choice(['thousand', 'million', 'billion'])}"


def code_name(rng: random.Random) -> str:
    a, b = rng.sample(WORDS, 2)
    style = rng.random()
    if style < 0.5:
        return a + b.capitalize()
    if style < 0.7:
        return a.capitalize() + b.capitalize()
    if style < 0.85:
        return f"{a} underscore {b}"
    return f"{a} dash {b}"


def file_name(rng: random.Random, spoken: bool) -> str:
    stem = rng.choice(WORDS + ["index", "main", "lib", "mod", "app", "model", "config", "package", "README"])
    ext, said = rng.choice(EXTENSIONS)
    return f"{stem} dot {said}" if spoken else f"{stem}.{ext}"


def path(rng: random.Random) -> str:
    parts = rng.sample(FOLDERS, rng.randint(1, 2))
    if rng.random() < 0.75:
        return " slash ".join(parts + [file_name(rng, True)])
    return "/".join(parts + [file_name(rng, False)])


def version(rng: random.Random) -> str:
    major, minor = rng.randint(0, 24), rng.randint(0, 40)
    return f"{major}.{minor}.{rng.randint(0, 20)}" if rng.random() < 0.5 else f"{major}.{minor}"


def date(rng: random.Random) -> str:
    day, month, year = rng.randint(1, 28), rng.choice(MONTHS), rng.randint(1800, 2031)
    form = rng.random()
    if form < 0.4:
        return f"{day} {month} {year}"
    if form < 0.7:
        return f"{month} {day}, {year}"
    if form < 0.85:
        return f"{month} {year}"
    return f"the {ordinal(day)} of {month}"


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def time_of_day(rng: random.Random) -> str:
    hour = rng.randint(1, 12)
    return rng.choice(
        [
            f"{hour} o'clock", f"half past {hour}", f"a quarter to {hour}", f"{hour} in the morning",
            f"{hour} in the afternoon", f"{hour} {rng.randint(10, 59)}", "noon", "midnight",
        ]
    )


def unit_amount(rng: random.Random) -> str:
    if rng.random() < 0.3:
        return f"{number(rng)} {rng.choice(SYMBOL_UNITS)}"
    one, many = rng.choice(UNITS)
    value = number(rng)
    return f"{value} {one if value == '1' else many}"


def math(rng: random.Random) -> str:
    a, b = rng.sample(MATH_TERMS, 2)
    m, n = rng.sample(ONES, 2)
    return rng.choice(
        [
            f"{a} squared plus {b} squared", f"{m} times {a}, plus {n}", f"the square root of {a}",
            f"{a} over {b}", f"the derivative of {a} with respect to {b}", f"the integral of {a} from {m} to {n}",
            f"{a} to the power of {n}", f"the sum of {a} for k from {m} to {n}", f"{a} minus {b}, all squared",
            f"the log of {a}", f"{a} is greater than {m}", f"{a} is at most {b}", f"the limit as {a} goes to {m}",
            f"the absolute value of {a} minus {b}", f"{a} plus {b} over {n}", f"{m} pi {a}",
            f"sine of {a} plus cosine of {b}", f"e to the {a}", f"{a} divided by {n}",
            f"the mean of {a} and {b}", f"{a} sub {m}", f"{a} prime", f"{m} thirds of {a}",
        ]
    )


def heading(rng: random.Random) -> str:
    return rng.choice(HEADINGS) if rng.random() < 0.5 else rng.choice(HEADING_TOPICS).capitalize()


def sentence(rng: random.Random) -> str:
    noun = rng.choice(NOUNS)
    verb, verbs = rng.choice(VERBS)
    tool = rng.choice(TOOLS)
    kind = rng.randrange(28)
    if kind == 0:
        return f"The {noun} has {number(rng)} {plural(rng.choice(NOUNS))}."
    if kind == 1:
        return f"It takes {unit_amount(rng)} to {verb} one {noun}."
    if kind == 2:
        return f"The limit is {unit_amount(rng)}, and the {noun} uses {unit_amount(rng)}."
    if kind == 3:
        return f"Version {version(rng)} of {tool} came out on {date(rng)}."
    if kind == 4:
        return f"Update {tool} to version {version(rng)} or later."
    if kind == 5:
        return f"The function {code_name(rng)} {verbs} the {noun}."
    if kind == 6:
        return f"Call {code_name(rng)} with the {noun} and {code_name(rng)}."
    if kind == 7:
        return f"Open the file {path(rng)}."
    if kind == 8:
        return f"The {noun} lives in {path(rng)}, next to {file_name(rng, rng.random() < 0.7)}."
    if kind == 9:
        return f"Here, {math(rng)} equals {math(rng)}."
    if kind == 10:
        return f"So we get {math(rng)}."
    if kind == 11:
        return f"{heading(rng)}. {heading(rng)}."
    if kind == 12:
        return f"Part {rng.choice(ONES[1:11])}. {heading(rng)}."
    if kind == 13:
        return f"Chapter {rng.randint(1, 30)}: {rng.choice(HEADING_TOPICS)}."
    if kind == 14:
        return f"The meeting is on {rng.choice(DAYS)}, {date(rng)}, at {time_of_day(rng)}."
    if kind == 15:
        return f"In {rng.randint(1700, 2030)}, the {noun} cost {unit_amount(rng)}."
    if kind == 16:
        return f"About {rng.randint(1, 99)}% of the {plural(noun)} pass, and {rng.randint(1, 20)}% fail."
    if kind == 17:
        return f"The {noun} runs at {unit_amount(rng)}, from {number(rng)} to {number(rng)}."
    if kind == 18:
        return f"Step {rng.randint(1, 12)}: {verb} the {noun} with {tool}."
    if kind == 19:
        return f"It is {rng.choice(['minus', 'plus'])} {number(rng)} degrees today, and {number(rng)} tomorrow."
    if kind == 20:
        return f"The {ordinal(rng.randint(1, 40))} {noun} is {unit_amount(rng)} long."
    if kind == 21:
        return f"{tool} and {rng.choice(TOOLS)} both {verb} the {noun}."
    if kind == 22:
        return f"The price is {rng.choice(['$', '€', '£'])}{number(rng)}, or {unit_amount(rng)} a month."
    if kind == 23:
        return f"Set {code_name(rng)} to {rng.choice(['true', 'false', 'null', number(rng), 'zero'])}."
    if kind == 24:
        return f"Is {math(rng)} the same as {math(rng)}?"
    if kind == 25:
        return f"Run {tool} in the folder {rng.choice(FOLDERS)}, then open {file_name(rng, True)}."
    if kind == 26:
        return f"Between {date(rng)} and {date(rng)}, the {noun} grew by {rng.randint(2, 300)}%."
    return f"The ratio is {rng.randint(1, 20)} to {rng.randint(1, 20)}, so {math(rng)}."


def templates(rng: random.Random, count: int = 12000) -> list[str]:
    """`count` template clips: one or two sentences each, all different."""
    out, seen = [], set()
    while len(out) < count:
        text = sentence(rng)
        if rng.random() < 0.3:
            text += " " + sentence(rng)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


# --- Spanish templates (issue #173): the same 28 kinds, in neutral Latin American Spanish. ----------
# English names above stay as they are, so `templates(rng)` gives the same list for a seed.
# A noun is (singular, plural, gender): the article and the indefinite word follow the gender.

ES_NOUNS = [
    ("archivo", "archivos", "m"), ("fotograma", "fotogramas", "m"), ("solicitud", "solicitudes", "f"),
    ("fila", "filas", "f"), ("capítulo", "capítulos", "m"), ("lote", "lotes", "m"), ("clip", "clips", "m"),
    ("prueba", "pruebas", "f"), ("imagen", "imágenes", "f"), ("capa", "capas", "f"),
    ("usuario", "usuarios", "m"), ("paquete", "paquetes", "m"), ("muestra", "muestras", "f"),
    ("fragmento", "fragmentos", "m"), ("token", "tokens", "m"), ("trabajador", "trabajadores", "m"),
    ("nodo", "nodos", "m"), ("página", "páginas", "f"), ("señal", "señales", "f"), ("paso", "pasos", "m"),
    ("confirmación", "confirmaciones", "f"), ("rama", "ramas", "f"), ("columna", "columnas", "f"),
    ("consulta", "consultas", "f"), ("servidor", "servidores", "m"), ("modelo", "modelos", "m"),
    ("voz", "voces", "f"), ("pista", "pistas", "f"), ("ventana", "ventanas", "f"),
    ("búfer", "búferes", "m"), ("hilo", "hilos", "m"), ("proceso", "procesos", "m"),
    ("clave", "claves", "f"), ("registro", "registros", "m"), ("diapositiva", "diapositivas", "f"),
]
ES_UNITS = [
    ("byte", "bytes"), ("kilobyte", "kilobytes"), ("megabyte", "megabytes"), ("gigabyte", "gigabytes"),
    ("terabyte", "terabytes"), ("milisegundo", "milisegundos"), ("segundo", "segundos"),
    ("minuto", "minutos"), ("hora", "horas"), ("día", "días"), ("semana", "semanas"),
    ("metro", "metros"), ("kilómetro", "kilómetros"), ("centímetro", "centímetros"),
    ("milímetro", "milímetros"), ("gramo", "gramos"), ("kilogramo", "kilogramos"), ("litro", "litros"),
    ("hercio", "hercios"), ("kilohercio", "kilohercios"), ("voltio", "voltios"), ("vatio", "vatios"),
    ("julio", "julios"), ("newton", "newtons"), ("grado", "grados"), ("píxel", "píxeles"),
    ("fotograma", "fotogramas"), ("muestra", "muestras"), ("token", "tokens"), ("paso", "pasos"),
    ("época", "épocas"), ("núcleo", "núcleos"), ("por ciento", "por ciento"),
    ("dólar", "dólares"), ("euro", "euros"), ("libra", "libras"),
]
ES_SYMBOL_UNITS = SYMBOL_UNITS
ES_MONTHS = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
    "noviembre", "diciembre",
]
ES_DAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
ES_TOOLS = TOOLS
ES_VERBS = [
    ("leer", "lee"), ("escribir", "escribe"), ("analizar", "analiza"), ("representar", "representa"),
    ("cargar", "carga"), ("guardar", "guarda"), ("construir", "construye"), ("comprobar", "comprueba"),
    ("enviar", "envía"), ("hacer", "hace"), ("dividir", "divide"), ("unir", "une"), ("ordenar", "ordena"),
    ("dibujar", "dibuja"), ("reproducir", "reproduce"), ("hablar", "habla"), ("contar", "cuenta"),
    ("encontrar", "encuentra"), ("abrir", "abre"), ("cerrar", "cierra"), ("iniciar", "inicia"),
    ("detener", "detiene"), ("exportar", "exporta"), ("importar", "importa"), ("imprimir", "imprime"),
]
ES_WORDS = [
    "leer", "escribir", "analizar", "representar", "cargar", "guardar", "construir", "comprobar", "enviar",
    "hacer", "dividir", "unir", "ordenar", "dibujar", "reproducir", "hablar", "contar", "encontrar", "abrir",
    "cerrar", "iniciar", "detener", "obtener", "ajustar", "actualizar", "crear", "eliminar", "mover",
    "copiar", "fusionar", "fotograma", "capítulo", "fila", "señal", "palabra", "tiempo", "audio", "token",
    "archivo", "ruta", "nombre", "tamaño", "color", "capa", "nodo", "árbol", "forma", "texto", "voz",
    "lote", "clip", "usuario", "configuración", "estado", "caché", "evento", "controlador", "elemento",
    "lista", "índice", "valor", "resultado", "error", "límite",
]
ES_EXTENSIONS = [
    ("ts", "t s"), ("js", "j s"), ("json", "json"), ("rs", "r s"), ("py", "pe i griega"), ("md", "m d"),
    ("toml", "toml"), ("yaml", "yaml"), ("html", "hache te eme ele"), ("css", "ce ese ese"),
    ("txt", "texto"), ("wav", "wav"), ("png", "pe ene ge"), ("svg", "ese ve ge"), ("onnx", "onnx"),
    ("lock", "lock"), ("csv", "ce ese ve"),
]
ES_FILE_STEMS = [
    "índice", "principal", "biblioteca", "módulo", "aplicación", "modelo", "configuración", "paquete", "README",
]
ES_HEADINGS = [
    "Introducción", "Resumen general", "Resumen", "Próximos pasos", "Por qué importa", "Cómo funciona", "La idea",
    "Un primer ejemplo", "Un segundo ejemplo", "La preparación", "El resultado", "Qué cambia", "Qué no cambia",
    "El problema", "La solución", "Límites", "Preguntas", "Recapitulación", "En la práctica", "Las reglas",
    "Palabras y tiempos", "Del texto al sonido", "Los datos", "El modelo", "Entrenamiento", "Pruebas",
    "El último paso", "Antes de empezar", "Unidades", "Formas", "Colores", "Números", "Fracciones",
    "Vectores", "Matrices", "Gráficas", "Funciones", "Límites", "Derivadas", "Integrales", "Probabilidad",
    "Ondas", "Fuerzas", "Energía", "Luz", "Sonido", "Memoria", "Archivos", "Redes", "Servidores", "Errores",
    "Registros", "Pruebas", "Lanzamientos", "Costos", "Velocidad", "Tamaño", "Calidad", "Una breve historia",
    "La visión general", "Una cosa más", "Pruébalo tú mismo", "Errores comunes", "Una mirada más cercana",
]
ES_HEADING_TOPICS = [
    "el caché", "el reloj", "la cuadrícula", "el navegador", "el motor", "el servidor", "la red", "un círculo",
    "un cuadrado", "un triángulo", "la pendiente", "el área", "la curva", "la suma", "el promedio", "el error",
    "la compilación", "las pruebas", "la voz", "el fotograma", "la línea de tiempo", "el lanzamiento",
    "el presupuesto", "los datos", "la cola", "la pila", "el montículo", "el árbol", "la gráfica", "la clave",
    "la señal", "el filtro", "el modelo", "la pérdida", "el gradiente", "el fragmento", "el lote",
    "la canalización", "el diseño", "la fuente",
]
ES_MATH_TERMS = [
    "x", "y", "z", "n", "k", "t", "a", "b", "c", "f de x", "g de t", "p", "q", "r", "teta", "alfa", "lambda",
    "sigma", "mu", "pi",
]
ES_ONES = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "doce", "medio"]
ES_HOUR_WORDS = [
    "una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce",
]


def article_es(noun: tuple) -> str:
    return "la" if noun[2] == "f" else "el"


def indefinite_es(noun: tuple) -> str:
    return "una" if noun[2] == "f" else "un"


def plural_article_es(noun: tuple) -> str:
    return "las" if noun[2] == "f" else "los"


def thousands_es(value: int) -> str:
    """`value` with a dot for each group of three digits, as in Spanish: 24000 is "24.000"."""
    digits, groups = str(value), []
    while digits:
        groups.append(digits[-3:])
        digits = digits[:-3]
    return ".".join(reversed(groups))


def number_es(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.3:
        return str(rng.randint(2, 99))
    if kind < 0.5:
        return str(rng.randint(100, 999))
    if kind < 0.65:
        return f"{rng.randint(1, 99)}.{rng.randint(0, 999):03d}"
    if kind < 0.8:
        return f"{rng.randint(0, 99)},{rng.randint(1, 99)}"
    if kind < 0.9:
        picked = rng.choice([128, 256, 300, 510, 512, 600, 1024, 1200, 2048, 4096, 8080, 24000, 44100, 48000])
        return thousands_es(picked)
    amount = rng.randint(1, 999)
    scale = rng.choice(["mil", "millón", "mil millones"])
    if scale == "millón":
        return "un millón" if amount == 1 else f"{amount} millones"
    return f"{amount} {scale}"


def code_name_es(rng: random.Random) -> str:
    a, b = rng.sample(ES_WORDS, 2)
    style = rng.random()
    if style < 0.5:
        return a + b.capitalize()
    if style < 0.7:
        return a.capitalize() + b.capitalize()
    if style < 0.85:
        return f"{a} guion bajo {b}"
    return f"{a} guion {b}"


def file_name_es(rng: random.Random, spoken: bool) -> str:
    stem = rng.choice(ES_WORDS + ES_FILE_STEMS)
    ext, said = rng.choice(ES_EXTENSIONS)
    return f"{stem} punto {said}" if spoken else f"{stem}.{ext}"


def path_es(rng: random.Random) -> str:
    parts = rng.sample(FOLDERS, rng.randint(1, 2))
    if rng.random() < 0.75:
        return " barra ".join(parts + [file_name_es(rng, True)])
    return "/".join(parts + [file_name_es(rng, False)])


def version_es(rng: random.Random) -> str:
    major, minor = rng.randint(0, 24), rng.randint(0, 40)
    return f"{major}.{minor}.{rng.randint(0, 20)}" if rng.random() < 0.5 else f"{major}.{minor}"


def ordinal_es(n: int, feminine: bool = False) -> str:
    return f"{n}.ª" if feminine else f"{n}.º"


def date_es(rng: random.Random) -> str:
    day, month, year = rng.randint(1, 28), rng.choice(ES_MONTHS), rng.randint(1800, 2031)
    form = rng.random()
    if form < 0.4:
        return f"{day} de {month} de {year}"
    if form < 0.7:
        return f"{day} de {month} de {year}"
    if form < 0.85:
        return f"{month} de {year}"
    return f"primero de {month}" if day == 1 else f"el día {day} de {month}"


def time_of_day_es(rng: random.Random) -> str:
    hour = rng.randint(1, 12)
    article, word = ("la", "una") if hour == 1 else ("las", ES_HOUR_WORDS[hour - 1])
    return rng.choice(
        [
            f"a {article} {word}", f"a {article} {word} y media", f"a {article} {word} menos cuarto",
            f"a {article} {word} de la mañana", f"a {article} {word} de la tarde",
            f"a {article} {word} y {rng.randint(10, 59)}", "al mediodía", "a medianoche",
        ]
    )


def unit_amount_es(rng: random.Random) -> str:
    if rng.random() < 0.3:
        value = number_es(rng)
        symbol = rng.choice(ES_SYMBOL_UNITS)
        return f"{value}%" if symbol == "%" else f"{value} {symbol}"
    one, many = rng.choice(ES_UNITS)
    value = number_es(rng)
    if "millón" in value or "millones" in value:
        return f"{value} de {many}"
    return f"{value} {one if value == '1' else many}"


def math_es(rng: random.Random) -> str:
    a, b = rng.sample(ES_MATH_TERMS, 2)
    m, n = rng.sample(ES_ONES, 2)
    return rng.choice(
        [
            f"{a} al cuadrado más {b} al cuadrado", f"{m} por {a}, más {n}", f"la raíz cuadrada de {a}",
            f"{a} sobre {b}", f"la derivada de {a} con respecto a {b}", f"la integral de {a} de {m} a {n}",
            f"{a} elevado a {n}", f"la suma de {a} para k de {m} a {n}", f"{a} menos {b}, todo al cuadrado",
            f"el logaritmo de {a}", f"{a} es mayor que {m}", f"{a} es como máximo {b}",
            f"el límite cuando {a} tiende a {m}", f"el valor absoluto de {a} menos {b}", f"{a} más {b} sobre {n}",
            f"{m} pi {a}", f"el seno de {a} más el coseno de {b}", f"e elevado a {a}", f"{a} dividido por {n}",
            f"la media de {a} y {b}", f"{a} subíndice {m}", f"{a} prima", f"{m} tercios de {a}",
        ]
    )


def heading_es(rng: random.Random) -> str:
    return rng.choice(ES_HEADINGS) if rng.random() < 0.5 else rng.choice(ES_HEADING_TOPICS).capitalize()


def sentence_es(rng: random.Random) -> str:
    noun = rng.choice(ES_NOUNS)
    verb, verbs = rng.choice(ES_VERBS)
    tool = rng.choice(ES_TOOLS)
    article = article_es(noun)
    kind = rng.randrange(28)
    if kind == 0:
        return f"{article.capitalize()} {noun[0]} tiene {number_es(rng)} {rng.choice(ES_NOUNS)[1]}."
    if kind == 1:
        return f"Tarda {unit_amount_es(rng)} en {verb} {indefinite_es(noun)} {noun[0]}."
    if kind == 2:
        return f"El límite es {unit_amount_es(rng)}, y {article} {noun[0]} usa {unit_amount_es(rng)}."
    if kind == 3:
        return f"La versión {version_es(rng)} de {tool} salió el {date_es(rng)}."
    if kind == 4:
        return f"Actualiza {tool} a la versión {version_es(rng)} o posterior."
    if kind == 5:
        return f"La función {code_name_es(rng)} {verbs} {article} {noun[0]}."
    if kind == 6:
        return f"Llama a {code_name_es(rng)} con {article} {noun[0]} y {code_name_es(rng)}."
    if kind == 7:
        return f"Abre el archivo {path_es(rng)}."
    if kind == 8:
        return f"{article.capitalize()} {noun[0]} vive en {path_es(rng)}, junto a {file_name_es(rng, rng.random() < 0.7)}."
    if kind == 9:
        return f"Aquí, {math_es(rng)} es igual a {math_es(rng)}."
    if kind == 10:
        return f"Así obtenemos {math_es(rng)}."
    if kind == 11:
        return f"{heading_es(rng)}. {heading_es(rng)}."
    if kind == 12:
        return f"Parte {rng.choice(ES_ONES[1:11])}. {heading_es(rng)}."
    if kind == 13:
        return f"Capítulo {rng.randint(1, 30)}: {rng.choice(ES_HEADING_TOPICS)}."
    if kind == 14:
        return f"La reunión es el {rng.choice(ES_DAYS)}, {date_es(rng)}, {time_of_day_es(rng)}."
    if kind == 15:
        return f"En {rng.randint(1700, 2030)}, {article} {noun[0]} costaba {unit_amount_es(rng)}."
    if kind == 16:
        return (
            f"Aproximadamente el {rng.randint(1, 99)}% de {plural_article_es(noun)} {noun[1]} pasa, "
            f"y el {rng.randint(1, 20)}% no pasa."
        )
    if kind == 17:
        return f"{article.capitalize()} {noun[0]} funciona a {unit_amount_es(rng)}, de {number_es(rng)} a {number_es(rng)}."
    if kind == 18:
        return f"Paso {rng.randint(1, 12)}: {verb} {article} {noun[0]} con {tool}."
    if kind == 19:
        return (
            f"Hoy hace {rng.choice(['menos', 'más'])} {number_es(rng)} grados, "
            f"y mañana hará {number_es(rng)} grados."
        )
    if kind == 20:
        return (
            f"{article.capitalize()} {ordinal_es(rng.randint(1, 40), noun[2] == 'f')} {noun[0]} "
            f"mide {unit_amount_es(rng)} de largo."
        )
    if kind == 21:
        return f"{tool} y {rng.choice(ES_TOOLS)} pueden {verb} {article} {noun[0]}."
    if kind == 22:
        return (
            f"El precio es {rng.choice(['US$', '$', '€', '£'])}{number_es(rng)}, "
            f"o {unit_amount_es(rng)} al mes."
        )
    if kind == 23:
        return f"Ajusta {code_name_es(rng)} a {rng.choice(['verdadero', 'falso', 'nulo', number_es(rng), 'cero'])}."
    if kind == 24:
        return f"¿Es {math_es(rng)} igual a {math_es(rng)}?"
    if kind == 25:
        folder = rng.choice(FOLDERS)
        return f"Ejecuta {tool} en la carpeta {folder}, y luego abre {file_name_es(rng, True)}."
    if kind == 26:
        return f"Entre {date_es(rng)} y {date_es(rng)}, {article} {noun[0]} creció un {rng.randint(2, 300)}%."
    return f"La proporción es {rng.randint(1, 20)} a {rng.randint(1, 20)}, así que {math_es(rng)}."


def templates_es(rng: random.Random, count: int = 12000) -> list[str]:
    """`count` Spanish template clips: one or two sentences each, all different."""
    out, seen = [], set()
    while len(out) < count:
        text = sentence_es(rng)
        if rng.random() < 0.3:
            text += " " + sentence_es(rng)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out
