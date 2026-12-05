import torch
from laya import Router
import os

from jogi_agent.utils import ask_clm_llm_choice, ask_laya_llm_choice

os.environ["HF_HOME"] = "/data_shared/tasyl/huggingface"
os.environ["HF_HUB_CACHE"] = "/data_shared/tasyl/huggingface/hub"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/data_shared/tasyl/huggingface/hub"
os.environ["TMPDIR"] = "/data_shared/tasyl/tmp"

os.makedirs("/data_shared/tasyl/huggingface/hub", exist_ok=True)
os.makedirs("/data_shared/tasyl/tmp", exist_ok=True)

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    router = Router(preload=True, device="cuda")
else:
    router = Router()  # downloads a checkpoint on first use; Router(preload=True) loads all three up front

state = "Hi, we were billed twice for March. Please refund the duplicate today or we will cancel our plan."
questions = {
    "department": {"type": "choice", "instructions": "Which department should handle this?",
                   "criteria": {"billing": "invoices, payments, refunds",
                                "technical": "bugs, outages, system errors",
                                "other": "everything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["not urgent", "soon", "blocking"]},
    "churn_risk": {"type": "noul", "instructions": "Does the user threaten to cancel or leave?"},
}

state2 = "Milyen szabályok vonatkoznak az egyéni vállalkozókra?"
questions2 = {
    "class": {"type": "choice", "instructions": "A kérdés jogi vagy nem jogi vonatkoztatású?",
            "criteria": {
            "LEGAL": "Joggal, adóval, Büntető Törvénykönyvel, Munkatörvénykönyvel, személyes adatokkal, Polgár Joggal, vagy egyéb jogi területhez kapcsolódó kérdés.",
            "NOT_LEGAL": "Nem joghoz kapcsolódó kérdések, játékszabályok, mindennapi kérdések."
        }
    }
}
result = router.predict(state2, questions2)
# print(result["answers"]["department"]["choice"])  # billing
# print(result["answers"]["churn_risk"]["noul"])    # probability the answer is yes
# print(result["routing"]["model"])

SYSTEM_PROMPT = f'''
        Te egy szigorú, bináris osztályozó modell (Router) vagy egy magyar jogi AI asszisztens rendszer kapujában.
        A feladatod a beérkező felhasználói üzenet szándékának (intent) vizsgálata és besorolása a korábbi beszélgetési kontextus figyelembevételével.

        Beszélgetési előzmény:
        "

        SZABÁLYOK:
        1. Két lehetséges kategória létezik:
           - "LEGAL": Ha a felhasználó kérdése vagy üzenete közvetlenül vagy közvetve magyar jogi szabályozással, törvényekkel (pl. Munka Törvénykönyve, Ptk., Btk., GDPR, Adójog, fogyasztóvédelem), hatósági eljárásokkal, szerződésekkel, munkaviszonnyal vagy jogi vitákkal kapcsolatos.
           - "NOT_LEGAL": Ha az üzenet:
             * Csupán üdvözlés, köszönés, elköszönés (pl. "Szia", "Jó napot", "Helló").
             * Megköszönés vagy udvariassági formula (pl. "Köszönöm", "Szuper, köszi", "Hálás vagyok").
             * Nem jogi témájú általános kérdés (pl. receptek, időjárás, matematika, programozás, popkultúra).
             * Értelmetlen szöveg, karakterhalmaz, tesztelés (pl. "asdasd", "123").
             * Általános csevegés vagy a modell képességeire vonatkozó kérdés (pl. "Ki vagy te?", "Hogy vagy?").

        2. BIZTONSÁGI / DÖNTÉSI IRÁNYELV:
           - Ha az üzenet köznapi megfogalmazású, de egyértelműen jogi helyzetre utal (pl. "Kirúgott a főnököm, mit csináljak?", "Átvert az eladó az interneten", "Nem kaptam fizetést"), akkor a besorolás: "LEGAL".
           - Ha bizonytalan vagy, de nincs benne konkrét jogi vagy jogszabályi elem, a válasz: "NOT_LEGAL".

        3. KIMENETI FORMÁTUM (SZIGORÚ):
           Kizárólag a két kulcsszó egyikét válaszold vissza, bármiféle írásjel, magyarázat, bevezető vagy szóköz nélkül, nagy betűvel írva:
           LEGAL
           vagy
           NOT_LEGAL
        '''

print(result["answers"]["class"])
print(result["answers"]["class"]["choice"])
print(result["routing"]["model"])

ask = ask_laya_llm_choice(
                state2, "A kérdés jogi vagy nem jogi vonatkoztatású?", {
            "LEGAL": "Joggal, adóval, Büntető Törvénykönyvel, Munkatörvénykönyvel, személyes adatokkal, Polgár Joggal, vagy egyéb jogi területhez kapcsolódó kérdés.",
            "NOT_LEGAL": "Nem joghoz kapcsolódó kérdések, játékszabályok, mindennapi kérdések."
        },
                SYSTEM_PROMPT, router, 0
            )

print(ask)