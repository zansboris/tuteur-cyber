"""Vigie – tuteur de cybersécurité (Render + Groq).

Variables d'environnement (Render → Environment) :
  GROQ_API_KEY   (obligatoire) clé API Groq, https://console.groq.com/keys
  ACCESS_CODE    (facultatif)  code d'accès à donner aux étudiants
  GROQ_MODEL     (facultatif)  modèle(s) pour les réponses, séparés par des virgules
  GROQ_MODEL_KW  (facultatif)  modèle(s) pour les mots-clés
"""
import glob
import json
import os
import re
import time

import numpy as np
import requests
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from rank_bm25 import BM25Okapi

ICI = os.path.dirname(os.path.abspath(__file__))
GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip().strip('"').strip("'")
ACCESS_CODE = os.environ.get("ACCESS_CODE", "").strip()
CANDIDATS = [m.strip() for m in os.environ.get("GROQ_MODEL", "").split(",") if m.strip()] + [
    "openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b",
    "qwen/qwen3-32b", "llama-3.1-8b-instant"]
CANDIDATS_KW = [m.strip() for m in os.environ.get("GROQ_MODEL_KW", "").split(",") if m.strip()] + [
    "llama-3.1-8b-instant", "openai/gpt-oss-20b", "llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
K = 5


# ================================================================== 1. Base de connaissances
def charger_attack(chemin=os.path.join(ICI, "attack.json")):
    docs = []
    for t in json.load(open(chemin, encoding="utf-8")):
        titre = f"{t['id']} {t['name']}"
        texte = (f"Tactics: {t['tactics']}. Platforms: {t['platforms']}.\n"
                 f"Description: {t['description']}\n"
                 f"Detection: {t['detection'] or 'not specified'}\n"
                 f"Mitigations: {t['mitigations'] or 'not specified'}")
        url = "https://attack.mitre.org/techniques/" + t["id"].replace(".", "/") + "/"
        docs.append((titre, texte, {"titre": titre, "url": url}))
    return docs


def charger_documents(dossier=os.path.join(ICI, "docs")):
    docs = []
    for f in glob.glob(f"{dossier}/**/*", recursive=True):
        nom = os.path.basename(f)
        ext = nom.lower().rsplit(".", 1)[-1]
        if nom == "LISEZMOI.txt":
            continue
        try:
            if ext == "pdf":
                from pypdf import PdfReader
                for i, p in enumerate(PdfReader(f).pages):
                    t = p.extract_text() or ""
                    if t.strip():
                        docs.append((nom, t, {"titre": f"{nom}, p. {i + 1}", "url": None}))
            elif ext in ("txt", "md"):
                docs.append((nom, open(f, encoding="utf-8", errors="ignore").read(),
                             {"titre": nom, "url": None}))
        except Exception as e:
            print("Ignoré :", f, e)
    return docs


def decouper(texte, taille=900, chevauchement=150):
    texte = " ".join(texte.split())
    return [texte[i:i + taille] for i in range(0, max(len(texte), 1), taille - chevauchement)]


def mots(t):
    return re.findall(r"[a-zà-ÿ0-9]+", t.lower())


chunks, sources = [], []
for _titre, _texte, _src in charger_attack() + charger_documents():
    for _m in decouper(_texte):
        chunks.append(f"{_titre}. {_m}")
        sources.append(_src)
bm25 = BM25Okapi([mots(c) for c in chunks])
print(f"{len(chunks)} morceaux indexés")


# ================================================================== 2. Groq
class QuotaAtteint(Exception):
    pass


class ErreurGroq(Exception):
    pass


def entetes():
    return {"Authorization": f"Bearer {GROQ_API_KEY}"}


def diagnostic_groq():
    if not GROQ_API_KEY:
        return None, "clé GROQ_API_KEY absente dans Render"
    try:
        r = requests.get(f"{GROQ_URL}/models", headers=entetes(), timeout=30)
    except Exception as e:
        return None, f"Groq injoignable ({e.__class__.__name__})"
    if r.status_code == 401:
        return None, "clé GROQ_API_KEY refusée par Groq (401) : recrée une clé et recolle-la dans Render"
    if r.status_code != 200:
        return None, f"Groq a répondu {r.status_code} : {r.text[:200]}"
    return {m["id"] for m in r.json().get("data", [])}, "ok"


DISPONIBLES, ETAT_GROQ = diagnostic_groq()
print("Groq :", ETAT_GROQ)
if DISPONIBLES:
    CANDIDATS = [m for m in CANDIDATS if m in DISPONIBLES] or sorted(DISPONIBLES)
    CANDIDATS_KW = [m for m in CANDIDATS_KW if m in DISPONIBLES] or CANDIDATS
    print("Modèle réponses :", CANDIDATS[0], "| mots-clés :", CANDIDATS_KW[0])


def nettoyer(texte):
    return re.sub(r"<think>.*?</think>", "", texte or "", flags=re.S).strip()


def _requete(modele, messages, max_tokens, json_mode, stream):
    corps = {"model": modele, "messages": messages, "max_tokens": max_tokens,
             "temperature": 0.2, "stream": stream}
    if "gpt-oss" in modele:
        corps["reasoning_effort"] = "low"
    if json_mode:
        corps["response_format"] = {"type": "json_object"}
    for essai in range(4):
        try:
            r = requests.post(f"{GROQ_URL}/chat/completions", json=corps, headers=entetes(),
                              timeout=120, stream=stream)
        except Exception as e:
            return None, f"Groq injoignable ({e.__class__.__name__})"
        if r.status_code == 429:
            if essai < 3:
                time.sleep(min(float(r.headers.get("retry-after", 8) or 8), 20))
                continue
            raise QuotaAtteint()
        if r.status_code == 400 and ("reasoning_effort" in corps or "response_format" in corps):
            corps.pop("reasoning_effort", None)   # option refusée : on réessaie sans
            corps.pop("response_format", None)
            continue
        if r.status_code == 401:
            raise ErreurGroq("clé GROQ_API_KEY refusée (401) : recrée une clé sur console.groq.com "
                             "et recolle-la dans Render")
        if r.status_code != 200:
            return None, f"{modele} → {r.status_code} : {r.text[:160]}"
        return r, None
    raise QuotaAtteint()


def groq(messages, max_tokens=900, rapide=False, json_mode=False):
    derniere = "aucun modèle disponible"
    for modele in (CANDIDATS_KW if rapide else CANDIDATS)[:4]:
        r, err = _requete(modele, messages, max_tokens, json_mode, stream=False)
        if r is None:
            derniere = err
            print("Groq :", err)
            continue
        return nettoyer(r.json()["choices"][0]["message"].get("content"))
    raise ErreurGroq(derniere)


def groq_flux(messages, max_tokens=900):
    """Renvoie la réponse morceau par morceau (streaming)."""
    derniere = "aucun modèle disponible"
    for modele in CANDIDATS[:4]:
        r, err = _requete(modele, messages, max_tokens, json_mode=False, stream=True)
        if r is None:
            derniere = err
            print("Groq :", err)
            continue
        tampon, dans_reflexion = "", None
        for brut in r.iter_lines():               # octets bruts, décodés en UTF-8 ligne par ligne
            ligne = brut.decode("utf-8", errors="replace") if isinstance(brut, bytes) else brut
            if not ligne or not ligne.startswith("data: "):
                continue
            donnees = ligne[6:]
            if donnees.strip() == "[DONE]":
                break
            try:
                bout = json.loads(donnees)["choices"][0]["delta"].get("content") or ""
            except (KeyError, IndexError, ValueError):
                continue
            if dans_reflexion is None:            # retire un éventuel bloc <think>…</think>
                tampon += bout
                if len(tampon) < 7 and "<think>".startswith(tampon.lstrip()):
                    continue
                if tampon.lstrip().startswith("<think>"):
                    dans_reflexion = True
                else:
                    dans_reflexion = False
                    yield tampon
                    continue
            if dans_reflexion:
                tampon += bout
                if "</think>" in tampon:
                    dans_reflexion = False
                    reste = tampon.split("</think>", 1)[1].lstrip()
                    if reste:
                        yield reste
                continue
            yield bout
        return
    raise ErreurGroq(derniere)


# ================================================================== 3. Recherche
def mots_cles_anglais(texte):
    kw = groq([
        {"role": "system", "content":
         "You convert a cybersecurity question (often in French) into English search keywords "
         "matching MITRE ATT&CK vocabulary: attack technique names, tactics, protocols, tools, "
         "detection and mitigation terms. Output ONLY 6 to 12 keywords separated by spaces."},
        {"role": "user", "content": texte},
    ], max_tokens=60, rapide=True)
    return kw.replace(",", " ")


def rechercher(texte, k=K):
    kw = mots_cles_anglais(texte)
    scores = bm25.get_scores(mots(kw) * 2 + mots(texte))
    choisis, vus = [], set()
    for i in np.argsort(scores)[::-1]:
        titre = sources[i]["titre"]
        if titre not in vus:
            choisis.append(int(i))
            vus.add(titre)
        if len(choisis) == k:
            break
    return choisis


# ================================================================== 4. Pédagogie
BASE = (
    "Tu es Vigie, un tuteur de cybersécurité bienveillant et rigoureux, pour des étudiants francophones "
    "d'Afrique de l'Ouest. Réponds toujours en français correct, avec des phrases courtes. "
    "Appuie-toi sur les extraits fournis (souvent en anglais) et cite-les entre crochets [1], [2]… "
    "Si un extrait n'est pas pertinent, ignore-le. Si les extraits ne suffisent pas, dis-le clairement "
    "avant de compléter avec prudence. N'invente jamais d'identifiant MITRE ATT&CK : cite uniquement "
    "ceux présents dans les extraits. Tu enseignes la défense : explique le principe d'une attaque, "
    "comment la détecter et s'en protéger, sans fournir de code malveillant ni de commandes d'attaque "
    "prêtes à l'emploi. Adapte le vocabulaire au niveau indiqué. Utilise du Markdown (titres ###, listes, gras)."
)
MODES = {
    "expliquer":
        "Explique pas à pas : définition, fonctionnement, exemple concret, détection, protection. "
        "Mentionne la technique ATT&CK correspondante si elle est dans les extraits. "
        "Pour la détection, ne cite que des signes propres à cette attaque. "
        "Termine par une section « ### Pour vérifier » avec 2 questions de compréhension.",
    "exercice":
        "Propose une étude de cas défensive réaliste (analyse de journaux, réponse à incident, durcissement). "
        "Structure exactement : « ### Contexte », « ### Ta mission », puis trois sections « ### Indice 1 », "
        "« ### Indice 2 », « ### Indice 3 » (de plus en plus précis), puis « ### Corrigé » détaillé. "
        "Si tu montres des journaux, mets-les dans un bloc de code.",
    "corriger":
        "L'étudiant donne une question et sa réponse. Commence par la ligne « **Note : X/10** ». "
        "Puis « ### Ce qui est juste », « ### À corriger ou compléter », et « ### Réponse modèle » concise.",
}
QUIZ_FORMAT = (
    'Réponds UNIQUEMENT avec un objet JSON de la forme : {"questions": [{"question": "…", '
    '"options": ["…", "…", "…", "…"], "reponse": 0, "explication": "… [n]"}]} '
    'avec exactement 5 questions, 4 options chacune, "reponse" = indice (0 à 3) de la seule bonne option.'
)
LONGUEUR = {"expliquer": 1100, "exercice": 1500, "corriger": 900}


def lire_json(texte):
    texte = nettoyer(texte)
    debut, fin = texte.find("{"), texte.rfind("}")
    if debut < 0 or fin < 0:
        raise ValueError("pas de JSON")
    donnees = json.loads(texte[debut:fin + 1])
    questions = []
    for q in donnees.get("questions", []):
        opts = [str(o) for o in q.get("options", [])][:4]
        rep = int(q.get("reponse", -1))
        if q.get("question") and len(opts) == 4 and 0 <= rep < 4:
            questions.append({"question": str(q["question"]), "options": opts,
                              "reponse": rep, "explication": str(q.get("explication", ""))})
    if len(questions) < 3:
        raise ValueError("quiz incomplet")
    return {"questions": questions[:5]}


def creer_quiz(texte, extraits, niveau):
    systeme = f"{BASE}\nNiveau : {niveau}."
    brouillon = groq([
        {"role": "system", "content": systeme},
        {"role": "user", "content":
            f"Extraits :\n{extraits}\n\nCrée un quiz de 5 questions à choix multiples sur : « {texte} ». "
            "Les questions portent sur les CONCEPTS : fonctionnement de l'attaque, signes de détection, "
            "mesures de protection. Les options sont des phrases en français, jamais des identifiants "
            "ATT&CK. Une seule bonne réponse par question, les autres plausibles mais clairement fausses. "
            "Varie la position de la bonne réponse. " + QUIZ_FORMAT},
    ], max_tokens=1600, json_mode=True)
    final = groq([
        {"role": "system", "content": systeme + "\nTu es maintenant relecteur de quiz."},
        {"role": "user", "content":
            f"Extraits :\n{extraits}\n\nSujet demandé : « {texte} »\n\nQuiz brouillon :\n{brouillon}\n\n"
            "Relis ce quiz : remplace les questions qui s'écartent du sujet ; si deux options sont "
            "défendables, réécris les mauvaises pour qu'elles soient clairement fausses ; vérifie que "
            "« reponse » désigne bien la bonne option ; chaque explication fait 1 ou 2 phrases avec sa "
            "source [n]. " + QUIZ_FORMAT},
    ], max_tokens=1600, json_mode=True)
    try:
        return lire_json(final)
    except Exception:
        return lire_json(brouillon)


# ================================================================== 5. Serveur web
app = FastAPI(title="Vigie")
app.mount("/static", StaticFiles(directory=os.path.join(ICI, "static")), name="static")


def code_valide(code):
    return not ACCESS_CODE or (code or "").strip() == ACCESS_CODE


@app.get("/")
def accueil():
    return FileResponse(os.path.join(ICI, "static", "index.html"))


@app.get("/sante")
def sante():
    return {"ok": True}


@app.post("/api/verifier")
async def verifier(req: Request):
    d = await req.json()
    return {"ok": code_valide(d.get("code")), "code_requis": bool(ACCESS_CODE)}


@app.post("/api/diagnostic")
async def diagnostic(req: Request):
    d = await req.json()
    if not code_valide(d.get("code")):
        return JSONResponse({"erreur": "code"}, status_code=403)
    disp, etat = diagnostic_groq()
    return {"groq": etat, "modele": CANDIDATS[0], "modele_mots_cles": CANDIDATS_KW[0],
            "modeles_disponibles": len(disp or []), "morceaux": len(chunks)}


def evenement(**kw):
    return json.dumps(kw, ensure_ascii=False) + "\n"


@app.post("/api/demander")
async def demander(req: Request):
    d = await req.json()
    texte = (d.get("texte") or "").strip()[:2000]
    mode = d.get("mode") if d.get("mode") in ("expliquer", "quiz", "exercice", "corriger") else "expliquer"
    niveau = d.get("niveau") if d.get("niveau") in ("Débutant", "Intermédiaire", "Avancé") else "Débutant"
    historique = [h for h in (d.get("historique") or [])[-6:]
                  if h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str)]

    def flux():
        if not code_valide(d.get("code")):
            yield evenement(type="erreur", texte="Code d'accès incorrect. Demande-le à ton enseignant.")
            return
        if not texte:
            yield evenement(type="erreur", texte="Écris d'abord une question ou un sujet.")
            return
        if not GROQ_API_KEY:
            yield evenement(type="erreur", texte="Le tuteur n'est pas configuré : clé GROQ_API_KEY manquante.")
            return
        try:
            yield evenement(type="etape", texte="Recherche dans MITRE ATT&CK…")
            requete = texte
            if len(texte) < 60:   # question de suivi courte : on ajoute la question précédente
                precedente = next((h["content"] for h in reversed(historique) if h["role"] == "user"), "")
                requete = f"{precedente[:300]} {texte}".strip()
            ids = rechercher(requete)
            extraits = "\n\n".join(f"[{n + 1}] ({sources[i]['titre']})\n{chunks[i]}" for n, i in enumerate(ids))
            yield evenement(type="sources", sources=[sources[i] for i in ids])

            if mode == "quiz":
                yield evenement(type="etape", texte="Rédaction du quiz…")
                quiz = creer_quiz(texte, extraits, niveau)
                yield evenement(type="quiz", quiz=quiz)
            else:
                yield evenement(type="etape", texte="Rédaction de la réponse…")
                messages = [{"role": "system", "content":
                             f"{BASE}\nNiveau : {niveau}.\nConsigne : {MODES[mode]}"}]
                for h in historique:
                    messages.append({"role": h["role"], "content": h["content"][:1500]})
                messages.append({"role": "user", "content":
                                 f"Extraits :\n{extraits}\n\nDemande de l'étudiant : {texte}"})
                for bout in groq_flux(messages, max_tokens=LONGUEUR[mode]):
                    yield evenement(type="jeton", texte=bout)
            yield evenement(type="fin")
        except QuotaAtteint:
            yield evenement(type="erreur", texte="Le tuteur reçoit beaucoup de demandes. "
                                                 "Attends une minute, puis renvoie ta question.")
        except ErreurGroq as e:
            print("Erreur Groq :", e)
            yield evenement(type="erreur", texte=f"Problème avec Groq : {e}")
        except Exception as e:
            print("Erreur :", repr(e))
            yield evenement(type="erreur", texte=f"Erreur inattendue ({e.__class__.__name__}). Renvoie ta question.")

    return StreamingResponse(flux(), media_type="application/x-ndjson",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
