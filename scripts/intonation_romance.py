"""The intonation texts of Portuguese (issue #191) and Spanish (#192), with the phonemes of our G2P.

    .venv/bin/python scripts/intonation_romance.py --language pt-BR --set <the set of the voice of today> \
        --g2p-data data/g2p-pt --aula <aula clone> --out data/texts/intonation-pt-br.jsonl

As scripts/intonation_texts.py does for George: it adds texts until the set and this list together have the shares of
`SHARES`. The texts come from `texts/<language>/intonation.txt`, then from the seeded templates below.

Each line of the output has `phonemes` (the label, in the symbols of the G2P) and `teacher` (what Kokoro reads for them:
aula_voice.g2p.romance.espeak). The phonemes are those of the text that
aula gives to the G2P, from the dictionary and the rules, where these are certain. A text
that they do not decide is left out. So is a text that Kokoro's letters cannot give back exactly.

Portuguese also gets texts with "muito": the G2P writes `mˈũj̃tʊ`, and eSpeak NG read another sound to the teacher. Both languages
get texts with the marks — … ( ) “ ”, which the old recordings do not have.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from aula_voice.data.testset import TestSet
from aula_voice.g2p.front import inputs
from aula_voice.g2p.romance import espeak
from aula_voice.g2p.romance.sentences import label, load

ROOT = Path(__file__).resolve().parent.parent
SEED = 191
FOLDER = {"pt-BR": "pt-br", "es-419": "es-419"}
SHARES = {"yes/no question": 0.05, "wh- question": 0.05, "short question": 0.02, "tag question": 0.01,
          "exclamation": 0.03, "short statement": 0.02, "list": 0.03}
EXTRA = {"question and answer": 200, "question inside": 150, "marks and rare sounds": 260, "short statement": 100}
WH = {"pt-BR": "que quê quem quando onde como qual quais quanto quanta quantos quantas porque aonde",
      "es-419": "qué quién quiénes cuándo dónde cómo cuál cuáles cuánto cuánta cuántos cuántas adónde"}
TAGS = {"pt-BR": r",\s*(não é|não \w+|né|certo|tá|combinado|acabou|foi|é|não acha)\s*\?$",
        "es-419": r",\s*¿?(no|verdad|cierto|sí|o sí|no crees|no es así|no es cierto|no te parece)\s*\?$"}

# {o}: the article, {n}: a noun, {a}: an adjective that agrees with it, {v}: a verb, {v3}: its form with "it", {vp}: its past.
# A capital gives the plural ({O} {N} {A}). A second noun is {o2} {n2}.
WORDS = {
    "pt-BR": {
        "nouns": "o servidor/os servidores a fila/as filas o modelo/os modelos o sinal/os sinais a bateria/as baterias a ponte/as pontes o motor/os motores o rio/os rios "
                 "o mercado/os mercados o contrato/os contratos a receita/as receitas o jardim/os jardins o trem/os trens o sensor/os sensores a câmera/as câmeras o banco/os bancos "
                 "o gráfico/os gráficos a curva/as curvas o triângulo/os triângulos o círculo/os círculos o vetor/os vetores a função/as funções o capítulo/os capítulos a janela/as janelas "
                 "o botão/os botões o arquivo/os arquivos a pasta/as pastas a rede/as redes o planeta/os planetas o vírus/os vírus a célula/as células a mola/as molas a bomba/as bombas "
                 "o forno/os fornos o vulcão/os vulcões a floresta/as florestas o museu/os museus a biblioteca/as bibliotecas a cozinha/as cozinhas o médico/os médicos a professora/as professoras "
                 "o piloto/os pilotos o motorista/os motoristas a empresa/as empresas a fábrica/as fábricas a carta/as cartas a reunião/as reuniões o relatório/os relatórios a aula/as aulas "
                 "a amostra/as amostras a medida/as medidas a média/as médias o erro/os erros o limite/os limites a órbita/as órbitas o filho/os filhos a folha/as folhas o jogo/os jogos "
                 "a mãe/as mães o irmão/os irmãos a estação/as estações o tempo/os tempos a ilha/as ilhas o espelho/os espelhos a mulher/as mulheres o caminho/os caminhos a viagem/as viagens",
        "adjectives": "frio/fria/frios/frias pronto/pronta/prontos/prontas quente/quente/quentes/quentes vazio/vazia/vazios/vazias cheio/cheia/cheios/cheias certo/certa/certos/certas "
                      "aberto/aberta/abertos/abertas quebrado/quebrada/quebrados/quebradas parado/parada/parados/paradas grande/grande/grandes/grandes lento/lenta/lentos/lentas "
                      "bonito/bonita/bonitos/bonitas seguro/segura/seguros/seguras simples/simples/simples/simples estranho/estranha/estranhos/estranhas velho/velha/velhos/velhas "
                      "novo/nova/novos/novas caro/cara/caros/caras pequeno/pequena/pequenos/pequenas atrasado/atrasada/atrasados/atrasadas",
        "verbs": "verificar/verifica/verificou medir/mede/mediu mudar/muda/mudou cancelar/cancela/cancelou dividir/divide/dividiu mover/move/moveu abrir/abre/abriu fechar/fecha/fechou "
                 "testar/testa/testou ler/lê/leu escrever/escreve/escreveu quebrar/quebra/quebrou trocar/troca/trocou limpar/limpa/limpou contar/conta/contou seguir/segue/seguiu "
                 "explicar/explica/explicou aprovar/aprova/aprovou terminar/termina/terminou encontrar/encontra/encontrou",
        "yes/no question": "{O1} {n} está {a}?|{O1} {n} é {a}?|{ON} {N} estão {A}?|{O1} {n} {v3} {o2} {n2}?|A gente {v3} {o} {n} primeiro?|Você pode {v} {o} {n} para mim?|"
                           "Devemos {v} {o} {n} antes de {v2} {o2} {n2}?|{O1} {n} {vp} {o2} {n2} de novo?|Alguém já {vp} {o} {n}?|Vale a pena {v} {o} {n}?|{O1} {n} ainda está {a}?|"
                           "Será que {o} {n} está {a}?|É {o} {n} que {v3} {o2} {n2}?|{O1} {n} está {a}, ou é {o2} {n2}?|Você {vp} {o} {n} sozinho?|{O1} {n} é muito {a}?|"
                           "Você quer {v} {o} {n}?|Dá para {v} {on} {N} hoje?",
        "wh- question": "O que {o} {n} faz?|Por que {o} {n} está {a}?|Como {o} {n} {v3} {o2} {n2}?|Quando {o} {n} {vp} {o2} {n2}?|Quem {vp} {o} {n}?|Quanto tempo leva para {v} {o} {n}?|"
                        "O que acontece se {o} {n} não {v3} {o2} {n2}?|Por que alguém iria {v} {o} {n}?|Onde estão {on} {N} agora?|Por que {o} {n} {vp} {o2} {n2}?|"
                        "Como {o} {n} pode ser tão {a}?|O que muda se {o} {n} ficar {a}?|Por que {on} {N} são {A}?|Quem vai {v} {o} {n} amanhã?|Onde fica {o} {n}?|"
                        "Por que {o} {n} é muito {a}?|Como a gente {v3} {o} {n}?|Quem disse que {o} {n} está {a}?",
        "short question": "{O1} {n}?|{ON} {N}?|E {o} {n}?|{O1} {n} {a}?|Só {o} {n}?|Está {a}?|E {on} {N}?|Mas {o} {n}?",
        "tag question": "{O1} {n} está {a}, não está?|{O1} {n} é {a}, não é?|Você {vp} {o} {n}, não foi?|Dá para {v} {o} {n}, não dá?|{O1} {n} {v3} {o2} {n2}, certo?|"
                        "{ON} {N} estão {A}, não estão?|Foi {o} {n}, não foi?|Vamos {v} {o} {n}, tá?|{O1} {n} está muito {a}, né?",
        "exclamation": "Que {n} {a}!|{O1} {n} está {a}!|Olha {o} {n}!|Cuidado com {o} {n}!|É {o} {n}!|{ON} {N} estão {A}!|Não vamos {v} {o} {n}!|A gente {vp} {o} {n}!|"
                       "Finalmente {o} {n} funciona!|Quero {v} {o} {n} agora!|{O1} {n} de novo não!|{O1} {n} está muito {a}!|Como {o} {n} é {a}!|Ninguém {vp} {o} {n}!",
        "short statement": "{O1} {n}.|Só {on} {N}.|É {o} {n}.|Está {a}.|Muito {a}.|{O1} {n}, talvez.|Nem {o} {n}.",
        "list": "{O1} {n}, {o2} {n2} e {o3} {n3}.|Primeiro {o} {n}, depois {o2} {n2} e no fim {o3} {n3}.|{O1} {n} {vp} {o2} {n2}, ficou {a} e parou.|"
                "Temos {on} {N}, {on2} {N2}, {on3} {N3} e muito mais.|{O1} {n} está {a}, {o2} {n2} não, e {o3} {n3} também não.",
        "answers": "Porque {o} {n} está {a}.|Ainda não.|Sim, muito.|Só quando {o} {n} está {a}.|Não, {on} {N}.|Depende.|Ninguém sabe ao certo.|Vamos ver {o} {n}.|Boa pergunta.",
        "heads": "Agora, |Mas então, |Nesse caso, |Se {o} {n} está {a}, |{O1} {n} está {a}. |Antes de {v} {o} {n}, |Me diga, ",
        "marks and rare sounds": "{O1} {n} é muito {a}.|Há muitos {Nm} {Am} aqui.|Há muitas {Nf} {Af} aqui.|{O1} {n} realmente {v3} {o2} {n2}.|{O1} {n} está {a} — e {o2} {n2} também.|"
                                 "{O1} {n} — {a}, como sempre — {v3} {o2} {n2}.|{O1} {n} está {a}… ou quase.|{O1} {n} (muito {a}) {v3} {o2} {n2}.|Ele {vp} {o} {n} (e {o2} {n2}) sozinho.|"
                                 "“{O1} {n} está {a}”, disse ela.|Eu {vp1} muito {o} {n}.|Muito depois, {o} {n} {vp} {o2} {n2}.|Ela provavelmente {vp} {o} {n}.|Eu jogo com {o} {n}, e o jogo é {am}.",
    },
    "es-419": {
        "nouns": "el servidor/los servidores la fila/las filas el modelo/los modelos la batería/las baterías el puente/los puentes el motor/los motores el río/los ríos "
                 "el mercado/los mercados el contrato/los contratos la receta/las recetas el jardín/los jardines el tren/los trenes el sensor/los sensores la cámara/las cámaras el banco/los bancos "
                 "el gráfico/los gráficos la curva/las curvas el triángulo/los triángulos el círculo/los círculos el vector/los vectores la función/las funciones el capítulo/los capítulos "
                 "la ventana/las ventanas el botón/los botones el archivo/los archivos la carpeta/las carpetas la red/las redes el planeta/los planetas la célula/las células el resorte/los resortes "
                 "la bomba/las bombas el horno/los hornos el volcán/los volcanes el bosque/los bosques el museo/los museos la biblioteca/las bibliotecas la cocina/las cocinas el médico/los médicos "
                 "la maestra/las maestras el piloto/los pilotos la empresa/las empresas la fábrica/las fábricas la carta/las cartas la reunión/las reuniones el informe/los informes la clase/las clases "
                 "la muestra/las muestras la medida/las medidas el error/los errores el límite/los límites la órbita/las órbitas el hijo/los hijos la hoja/las hojas el juego/los juegos "
                 "la madre/las madres el hermano/los hermanos la estación/las estaciones la isla/las islas el espejo/los espejos la mujer/las mujeres el camino/los caminos el viaje/los viajes "
                 "la calle/las calles la llave/las llaves la lluvia/las lluvias el niño/los niños la montaña/las montañas",
        "adjectives": "frío/fría/fríos/frías listo/lista/listos/listas caliente/caliente/calientes/calientes vacío/vacía/vacíos/vacías lleno/llena/llenos/llenas "
                      "abierto/abierta/abiertos/abiertas roto/rota/rotos/rotas grande/grande/grandes/grandes lento/lenta/lentos/lentas bonito/bonita/bonitos/bonitas "
                      "seguro/segura/seguros/seguras simple/simple/simples/simples extraño/extraña/extraños/extrañas viejo/vieja/viejos/viejas nuevo/nueva/nuevos/nuevas "
                      "caro/cara/caros/caras pequeño/pequeña/pequeños/pequeñas limpio/limpia/limpios/limpias",
        "verbs": "revisar/revisa/revisó medir/mide/midió cambiar/cambia/cambió cancelar/cancela/canceló dividir/divide/dividió mover/mueve/movió abrir/abre/abrió cerrar/cierra/cerró "
                 "probar/prueba/probó leer/lee/leyó escribir/escribe/escribió romper/rompe/rompió limpiar/limpia/limpió contar/cuenta/contó seguir/sigue/siguió explicar/explica/explicó "
                 "aprobar/aprueba/aprobó terminar/termina/terminó encontrar/encuentra/encontró",
        "yes/no question": "¿{O1} {n} está {a}?|¿{O1} {n} es {a}?|¿{ON} {N} están {A}?|¿{O1} {n} {v3} {o2} {n2}?|¿Puedes {v} {o} {n} por mí?|¿Debemos {v} {o} {n} antes de {v2} {o2} {n2}?|"
                           "¿{O1} {n} {vp} {o2} {n2} otra vez?|¿Alguien ya {vp} {o} {n}?|¿Vale la pena {v} {o} {n}?|¿Todavía está {a} {o} {n}?|¿Está {a} {o} {n}?|¿Es {o} {n} que {v3} {o2} {n2}?|"
                           "¿{O1} {n} está {a}, o es {o2} {n2}?|¿Es muy {a} {o} {n}?|¿Quieres {v} {o} {n}?|¿Se puede {v} {o} {n} hoy?",
        "wh- question": "¿Qué hace {o} {n}?|¿Por qué está {a} {o} {n}?|¿Cómo {v3} {o} {n} {o2} {n2}?|¿Cuándo {vp} {o} {n} {o2} {n2}?|¿Quién {vp} {o} {n}?|¿Cuánto tiempo toma {v} {o} {n}?|"
                        "¿Qué pasa si {o} {n} no {v3} {o2} {n2}?|¿Por qué alguien querría {v} {o} {n}?|¿Dónde están {on} {N} ahora?|¿Por qué {vp} {o} {n} {o2} {n2}?|¿Cómo puede ser tan {a} {o} {n}?|"
                        "¿Qué cambia si {o} {n} queda {a}?|¿Por qué son {A} {on} {N}?|¿Quién va a {v} {o} {n} mañana?|¿Dónde queda {o} {n}?|¿Quién dijo que {o} {n} está {a}?",
        "short question": "¿{O1} {n}?|¿{ON} {N}?|¿Y {o} {n}?|¿{O1} {n} {a}?|¿Solo {o} {n}?|¿Está {a}?|¿Y {on} {N}?|¿Pero {o} {n}?",
        "tag question": "{O1} {n} está {a}, ¿no?|{O1} {n} es {a}, ¿verdad?|Se puede {v} {o} {n}, ¿no crees?|{O1} {n} {v3} {o2} {n2}, ¿cierto?|{ON} {N} están {A}, ¿verdad?|Fue {o} {n}, ¿no?|"
                        "Vamos a {v} {o} {n}, ¿sí?|{O1} {n} está muy {a}, ¿no es cierto?",
        "exclamation": "¡Qué {n} tan {a}!|¡{O1} {n} está {a}!|¡Mira {o} {n}!|¡Cuidado con {o} {n}!|¡Es {o} {n}!|¡{ON} {N} están {A}!|¡No vamos a {v} {o} {n}!|¡Por fin funciona {o} {n}!|"
                       "¡Quiero {v} {o} {n} ahora!|¡Otra vez {o} {n}!|¡{O1} {n} está muy {a}!|¡Qué {a} es {o} {n}!|¡Nadie {vp} {o} {n}!",
        "short statement": "{O1} {n}.|Solo {on} {N}.|Es {o} {n}.|Está {a}.|Muy {a}.|{O1} {n}, tal vez.|Ni {o} {n}.",
        "list": "{O1} {n}, {o2} {n2} y {o3} {n3}.|Primero {o} {n}, después {o2} {n2} y al final {o3} {n3}.|{O1} {n} {vp} {o2} {n2}, quedó {a} y se detuvo.|"
                "Tenemos {on} {N}, {on2} {N2}, {on3} {N3} y mucho más.|{O1} {n} está {a}, {o2} {n2} no, y {o3} {n3} tampoco.",
        "answers": "Porque {o} {n} está {a}.|Todavía no.|Sí, mucho.|Solo cuando {o} {n} está {a}.|No, {on} {N}.|Depende.|Nadie lo sabe con certeza.|Vamos a ver {o} {n}.|Buena pregunta.",
        "heads": "Ahora bien, |Pero entonces, |En ese caso, |Si {o} {n} está {a}, |{O1} {n} está {a}. |Antes de {v} {o} {n}, |Dime, ",
        "marks and rare sounds": "{O1} {n} es realmente {a}.|{O1} {n} normalmente {v3} {o2} {n2}.|{O1} {n} está {a} — y {o2} {n2} también.|{O1} {n} — {a}, como siempre — {v3} {o2} {n2}.|"
                                 "{O1} {n} está {a}… o casi.|{O1} {n} (muy {a}) {v3} {o2} {n2}.|Él {vp} {o} {n} (y {o2} {n2}) sin ayuda.|“{O1} {n} está {a}”, dijo ella.|"
                                 "Probablemente {vp} {o} {n}.|Finalmente {o} {n} {vp} {o2} {n2}.",
    },
}


def kind(text: str, code: str) -> str:
    """The kind of a text from its last sentence, as text_kinds.kind for English."""
    last = [p for p in re.split(r"(?<=[.!?…])[\"”)]*\s+", text.strip()) if re.search(r"\w", p)][-1:] or [text]
    last = last[0].strip().rstrip('"”) ')
    words, total = re.findall(r"\w+", last.lower()), len(re.findall(r"\w+", text))
    if last.endswith("?"):
        if total <= 3:
            return "short question"
        if re.search(TAGS[code], last, re.I):
            return "tag question"
        return "wh- question" if set(words[:3]) & set(WH[code].split()) else "yes/no question"
    if last.endswith("!"):
        return "exclamation"
    if total <= 4:
        return "short statement"
    if last.count(",") >= 2 and re.search(r"\b(e|ou|y|o)\b", last.split(",")[-1]):
        return "list"
    return "statement"


class Maker:
    """Seeded sentences from the templates of a language."""

    def __init__(self, code: str, rng: random.Random):
        w = WORDS[code]
        self.w, self.rng, self.code = w, rng, code
        self.nouns = [tuple(part.split(" ", 1) for part in pair.split("/")) for pair in re.findall(r"\S+ [^/ ]+/\S+ \S+", w["nouns"])]
        self.adjectives = [a.split("/") for a in w["adjectives"].split()]
        self.verbs = [v.split("/") for v in w["verbs"].split()]

    def fill(self, template: str) -> str:
        r = self.rng
        nouns, values = r.sample(self.nouns, 3), {}
        adjective, (verb, verb2) = r.choice(self.adjectives), r.sample(self.verbs, 2)
        for n, ((o, word), (on, words)) in enumerate(nouns):
            tail = str(n + 1) if n else ""
            values |= {"o" + tail: o, "n" + tail: word, "on" + tail: on, "N" + tail: words}
        female = nouns[0][0][0] in ("a", "la")
        values |= {"O1": values["o"].capitalize(), "ON": values["on"].capitalize(), "a": adjective[female], "A": adjective[2 + female], "am": adjective[0],
                   "Am": adjective[2], "Af": adjective[3], "v": verb[0], "v3": verb[1], "vp": verb[2], "v2": verb2[0],
                   "Nm": r.choice([p[1][1] for p in self.nouns if p[0][0] in ("o", "el")]), "Nf": r.choice([p[1][1] for p in self.nouns if p[0][0] in ("a", "la")])}
        values["vp1"] = "quero " + verb[0]
        text = re.sub(r"\{(\w+)\}", lambda m: values[m[1]], template)
        if self.code == "pt-BR":  # "com o", but "de o" is "do"
            return re.sub(r"\bEu quero (\w+) muito", r"Eu quero muito \1", text)
        return re.sub(r"\ba el\b", "al", re.sub(r"\bde el\b", "del", text))

    def make(self, group: str) -> str:
        r, w = self.rng, self.w
        if group in ("question and answer", "question inside"):
            question = self.fill(r.choice((w["yes/no question"] + "|" + w["wh- question"]).split("|")))
            if group == "question and answer":
                return question + " " + self.fill(r.choice(w["answers"].split("|")))
            head = self.fill(r.choice(w["heads"].split("|")))
            if head.endswith(", "):
                question = re.sub(r"\w", lambda m: m[0].lower(), question, count=1)
            return head + question
        return self.fill(r.choice(w[group].split("|")))


def hand(path: Path) -> dict[str, list[str]]:
    out, section = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:]
        elif line and not line.startswith("#"):
            out.setdefault(section, []).append(" ".join(line.split()))
    return out


def targets(base: Counter, total: int) -> dict[str, int]:
    """As scripts/intonation_texts.py: the set and the new texts together have SHARES."""
    need = {k: s for k, s in SHARES.items() if base[k] < s * total}
    share = sum(need.values())
    new = (share * total - sum(base[k] for k in need)) / (1 - share)
    return {k: max(0, round(v * (total + new) - base[k])) for k, v in need.items()}


def phonemes(text: str, language, code: str) -> tuple[str, str] | None:
    """(the label, what the teacher reads), or None when the rules or the letters of Kokoro do not decide."""
    said = inputs([text], code)[0]
    found = [label(sentence, language).ipa for sentence in said]
    if not found or None in found:
        return None
    found = re.sub("[¿¡]", "", " ".join(found))
    read = espeak.teacher(found, code)
    words = espeak.WORD.findall(re.sub("[¿¡]", "", " ".join(said)))
    back = espeak.convert(read, code, words if len(words) == len(espeak.WORD.findall(read)) else None)
    return (found, read) if back is not None and espeak.text(back) == found else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--language", choices=tuple(FOLDER), required=True)
    p.add_argument("--set", type=Path, required=True, help="the set that gets the new texts")
    p.add_argument("--g2p-data", type=Path, required=True, help="the data folder of the G2P, with dictionary.jsonl")
    p.add_argument("--aula", type=Path, required=True, help="a clone of aula: its projects/ are the test set")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    code = args.language
    rows = [json.loads(line) for f in sorted(args.set.glob("shards/*/rows.jsonl")) for line in f.read_text(encoding="utf-8").splitlines()]
    texts = [r["text"] for r in rows if r["kept"]]
    base = Counter(kind(t, code) for t in texts)
    language, testset = load(args.g2p_data, code), TestSet.from_aula(args.aula)
    key = lambda t: (" ".join(re.findall(r"\w+", t.lower())), t.strip()[-1:])  # noqa: E731
    seen = {key(t) for t in texts}
    want = targets(base, len(texts))
    for name, count in EXTRA.items():
        want[name] = want.get(name, 0) + count
    maker, lines = Maker(code, random.Random(SEED)), hand(ROOT / "texts" / FOLDER[code] / "intonation.txt")
    out, left, written, examples = [], Counter(), Counter(), []

    def offer(group: str, text: str) -> None:
        if key(text) in seen:
            left["repeat"] += 1
        elif testset.match(text):
            left["test set"] += 1
        elif (found := phonemes(text, language, code)) is None:
            left["phonemes"] += 1
            examples.append(text)
        else:
            seen.add(key(text))
            written[group] += 1
            out.append({"source": "intonation-" + re.sub("[^a-z]+", "-", group), "text": text, "phonemes": found[0], "teacher": found[1]})

    for group, count in want.items():
        for text in lines.get(group, []):
            offer(group, text)
        for _ in range(100 * count):
            if written[group] >= count:
                break
            offer(group, maker.make(group))
    maker.rng.shuffle(out)
    numbers = Counter()
    for row in out:
        numbers[row["source"]] += 1
        row["id"] = f"{row['source']}-{numbers[row['source']]:05d}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    both = base + Counter(kind(r["text"], code) for r in out)
    print(json.dumps({"texts": len(out), "by_group": written, "left_out": left, "left_out_examples": examples[:25],
                      "share_before": {k: round(v / len(texts), 4) for k, v in base.items()},
                      "share_after": {k: round(v / sum(both.values()), 4) for k, v in both.items()}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
