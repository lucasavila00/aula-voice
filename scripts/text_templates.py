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
        if rng.random() < 0.45:
            text += " " + sentence(rng)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out
