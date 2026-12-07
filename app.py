"""Tuteur de cybersécurité – version gratuite (Render + Groq).

Variables d'environnement :
  GROQ_API_KEY   (obligatoire) clé API Groq, https://console.groq.com/keys
  ACCESS_CODE    (facultatif)  code d'accès à donner aux étudiants
  GROQ_MODEL     (facultatif)  modèle pour les réponses
  GROQ_MODEL_KW  (facultatif)  petit modèle pour les mots-clés
"""
import glob
import json
import os
import re
import time

import gradio as gr
import numpy as np
import requests
from rank_bm25 import BM25Okapi

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_MODEL_KW = os.environ.get("GROQ_MODEL_KW", "llama-3.1-8b-instant")
ACCESS_CODE = os.environ.get("ACCESS_CODE", "").strip()
K = 5  # nombre d'extraits envoyés au modèle


# ------------------------------------------------------------------ 1. Base de connaissances
def charger_attack(chemin="attack.json"):
    docs = []
    for t in json.load(open(chemin, encoding="utf-8")):
        titre = f"{t['id']} {t['name']}"
        texte = (f"Tactics: {t['tactics']}. Platforms: {t['platforms']}.\n"
                 f"Description: {t['description']}\n"
                 f"Detection: {t['detection'] or 'not specified'}\n"
                 f"Mitigations: {t['mitigations'] or 'not specified'}")
        docs.append((titre, texte, f"MITRE ATT&CK {titre}"))
    return docs


def charger_documents(dossier="docs"):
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
                        docs.append((nom, t, f"{nom}, p. {i + 1}"))
            elif ext in ("txt", "md"):
                docs.append((nom, open(f, encoding="utf-8", errors="ignore").read(), nom))
        except Exception as e:
            print("Ignoré :", f, e)
    return docs


def decouper(texte, taille=900, chevauchement=150):
    texte = " ".join(texte.split())
    return [texte[i:i + taille] for i in range(0, max(len(texte), 1), taille - chevauchement)]


def mots(t):
    return re.findall(r"[a-zà-ÿ0-9]+", t.lower())


chunks, sources = [], []
for titre, texte, src in charger_attack() + charger_documents():
    for m in decouper(texte):
        chunks.append(f"{titre}. {m}")
        sources.append(src)
bm25 = BM25Okapi([mots(c) for c in chunks])
print(f"{len(chunks)} morceaux indexés")


# ------------------------------------------------------------------ 2. Appel à Groq
class QuotaAtteint(Exception):
    pass


def groq(messages, max_tokens=900, modele=None, essais=3):
    modele = modele or GROQ_MODEL
    corps = {"model": modele, "messages": messages, "max_tokens": max_tokens, "temperature": 0.2}
    if "gpt-oss" in modele:
        corps["reasoning_effort"] = "low"
    for essai in range(essais):
        r = requests.post(GROQ_URL, json=corps, timeout=120,
                          headers={"Authorization": f"Bearer {GROQ_API_KEY}"})
        if r.status_code == 429:  # trop de demandes en même temps : on patiente
            attente = min(float(r.headers.get("retry-after", 10)), 30)
            if essai < essais - 1:
                time.sleep(attente)
                continue
            raise QuotaAtteint()
        r.raise_for_status()
        return (r.json()["choices"][0]["message"].get("content") or "").strip()
    raise QuotaAtteint()


# ------------------------------------------------------------------ 3. Recherche
def mots_cles_anglais(texte):
    kw = groq([
        {"role": "system", "content":
         "You convert a cybersecurity question (often in French) into English search keywords "
         "matching MITRE ATT&CK vocabulary: attack technique names, tactics, protocols, tools, "
         "detection and mitigation terms. Output ONLY 6 to 12 keywords separated by spaces."},
        {"role": "user", "content": texte},
    ], max_tokens=40, modele=GROQ_MODEL_KW)
    return kw.replace(",", " ")


def rechercher(texte, k=K):
    kw = mots_cles_anglais(texte)
    scores = bm25.get_scores(mots(kw) * 2 + mots(texte))  # les mots-clés anglais comptent double
    choisis, vus = [], set()
    for i in np.argsort(scores)[::-1]:
        if sources[i] not in vus:
            choisis.append(int(i))
            vus.add(sources[i])
        if len(choisis) == k:
            break
    return choisis


# ------------------------------------------------------------------ 4. Le tuteur
BASE = (
    "Tu es un tuteur de cybersécurité bienveillant et rigoureux, pour des étudiants francophones. "
    "Réponds toujours en français correct. Appuie-toi sur les extraits fournis (souvent en anglais) "
    "et cite-les entre crochets [1], [2]… Si un extrait n'est pas pertinent, ignore-le. "
    "Si les extraits ne suffisent pas, dis-le clairement avant de compléter avec prudence. "
    "N'invente jamais d'identifiant MITRE ATT&CK : cite uniquement ceux présents dans les extraits. "
    "Tu enseignes la défense : explique le principe d'une attaque, comment la détecter et s'en protéger, "
    "sans fournir de code malveillant ni de commandes d'attaque prêtes à l'emploi. "
    "Adapte le vocabulaire au niveau indiqué."
)
MODES = {
    "Expliquer":
        "Explique pas à pas : définition, fonctionnement, exemple concret, détection, protection. "
        "Mentionne la technique ATT&CK correspondante si elle est dans les extraits. "
        "Pour la détection, ne cite que des signes propres à cette attaque. "
        "Termine par 2 questions pour vérifier la compréhension.",
    "Quiz":
        "Crée un quiz de 5 questions à choix multiples sur les CONCEPTS du sujet : comment l'attaque fonctionne, "
        "quels signes permettent de la détecter, quelles mesures la préviennent. "
        "INTERDIT : des options qui sont des identifiants ou des noms de techniques ATT&CK (ex. « T1566 »). "
        "Les options sont des phrases ou des notions en français. "
        "Chaque question a UNE SEULE bonne réponse ; les 3 autres sont plausibles mais clairement fausses. "
        "Ne mets AUCUN corrigé sous les questions : le corrigé vient une seule fois, à la fin. "
        "Respecte exactement ce format :\n"
        "**Question 1 :** …\nA) …\nB) …\nC) …\nD) …\n\n(… questions 2 à 5 …)\n\n"
        "### Corrigé\n1. B – explication en une ou deux phrases [n]\n2. …",
    "Exercice":
        "Propose une étude de cas défensive réaliste (analyse de logs, réponse à incident, durcissement d'un système). "
        "Donne : 1) le contexte et l'énoncé, 2) trois indices progressifs, 3) sous le titre « Corrigé », la solution détaillée.",
    "Corriger ma réponse":
        "L'étudiant donne une question et sa réponse. Note-la sur 10, liste ce qui est juste, "
        "ce qui manque ou est faux, puis donne une réponse modèle concise.",
}
LONGUEUR = {"Expliquer": 1000, "Quiz": 1400, "Exercice": 1400, "Corriger ma réponse": 800}


def relire_quiz(texte, extraits, brouillon, niveau):
    return groq([
        {"role": "system", "content": f"{BASE}\nNiveau : {niveau}.\nTu es maintenant relecteur de quiz."},
        {"role": "user", "content":
            f"Extraits :\n{extraits}\n\nSujet demandé : « {texte} »\n\nQuiz brouillon :\n{brouillon}\n\n"
            "Relis ce quiz et renvoie sa version finale :\n"
            "1. Chaque question doit porter directement sur le sujet demandé ; remplace celles qui s'en écartent.\n"
            "2. Pour chaque question, UNE SEULE option doit être correcte. Si deux options sont défendables, "
            "réécris les mauvaises pour qu'elles soient clairement fausses.\n"
            "3. Les options restent des phrases en français, jamais des identifiants ATT&CK.\n"
            "Renvoie le quiz complet (5 questions, options A à D), puis le titre « ### Corrigé » avec, "
            "pour chaque question : le numéro, la lettre, et une explication d'une ou deux phrases [n]. "
            "N'écris rien d'autre."},
    ], max_tokens=1500)


def tuteur(texte, mode, niveau, code=""):
    texte = (texte or "").strip()
    if ACCESS_CODE and (code or "").strip() != ACCESS_CODE:
        return "### 🔒 Code d'accès incorrect\nDemande le code d'accès à ton enseignant."
    if not texte:
        return "Écris d'abord un sujet ou une question."
    if not GROQ_API_KEY:
        return "⚠️ Le tuteur n'est pas encore configuré (clé GROQ_API_KEY manquante)."
    try:
        ids = rechercher(texte)
        extraits = "\n\n".join(f"[{n + 1}] ({sources[i]})\n{chunks[i]}" for n, i in enumerate(ids))
        reponse = groq([
            {"role": "system", "content": f"{BASE}\nNiveau : {niveau}.\nConsigne : {MODES[mode]}"},
            {"role": "user", "content": f"Extraits :\n{extraits}\n\nDemande de l'étudiant : {texte}"},
        ], max_tokens=LONGUEUR[mode])
        if mode == "Quiz":
            reponse = relire_quiz(texte, extraits, reponse, niveau)
    except QuotaAtteint:
        return ("### ⏳ Beaucoup de demandes en ce moment\n"
                "Le tuteur est très sollicité. Attends une minute, puis réessaie.")
    except Exception as e:
        print("Erreur :", repr(e))
        return "### ⚠️ Erreur temporaire\nRéessaie dans un instant."
    refs = "\n".join(f"[{n + 1}] {sources[i]}" for n, i in enumerate(ids))
    return f"{reponse}\n\n---\n**Sources :**\n\n{refs}"


# ------------------------------------------------------------------ 5. Interface
with gr.Blocks(title="Tuteur de cybersécurité") as demo:
    gr.Markdown(
        "# 🛡️ Tuteur de cybersécurité\n"
        "**Institut Supérieur de Mamou – Programme IoT**\n\n"
        "Pose une question, choisis un mode et un niveau. Les réponses s'appuient sur MITRE ATT&CK. "
        "Une réponse prend 5 à 30 secondes."
    )
    with gr.Row():
        with gr.Column(scale=1):
            code = gr.Textbox(label="Code d'accès (donné par ton enseignant)", type="password",
                              visible=bool(ACCESS_CODE))
            texte = gr.Textbox(label="Sujet, question ou ta réponse à corriger", lines=5,
                               placeholder="Ex. : Comment détecter une attaque par force brute sur SSH ?")
            mode = gr.Radio(list(MODES), value="Expliquer", label="Mode")
            niveau = gr.Radio(["Débutant", "Intermédiaire", "Avancé"], value="Débutant", label="Niveau")
            bouton = gr.Button("Demander au tuteur", variant="primary")
        with gr.Column(scale=2):
            sortie = gr.Markdown()
    gr.Examples(
        examples=[
            ["Qu'est-ce qu'une attaque par force brute sur SSH ?", "Expliquer", "Débutant"],
            ["Le phishing et le vol d'identifiants", "Quiz", "Intermédiaire"],
            ["Détecter un scan de ports dans des journaux réseau", "Exercice", "Débutant"],
            ["Question : qu'est-ce qu'un IDS ? Réponse : un pare-feu qui bloque les virus.",
             "Corriger ma réponse", "Débutant"],
        ],
        inputs=[texte, mode, niveau],
    )
    bouton.click(tuteur, inputs=[texte, mode, niveau, code], outputs=sortie)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2, max_size=40).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
