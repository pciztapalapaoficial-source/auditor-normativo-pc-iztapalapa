import os
import re
import json
from datetime import datetime
import streamlit as st
import pymupdf
import requests
import urllib3
import numpy as np
import pandas as pd
from curl_cffi import requests as cffi_requests
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

st.set_page_config(
    page_title="Auditor Normativo RAG - PC Iztapalapa",
    page_icon="🛡️",
    layout="wide",
)

# =========================================================
# 1. CONFIGURACIÓN Y CLIENTE GEMINI (API GRATUITA)
# =========================================================
CORPUS_DIR = "./corpus_normativo"
os.makedirs(CORPUS_DIR, exist_ok=True)


def obtener_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


API_KEY = obtener_api_key()
client = genai.Client(api_key=API_KEY) if API_KEY else None

# El modelo más veloz primero para respuestas en pocos segundos
MODELOS_GEMINI = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

DOCUMENTOS_OFICIALES = [
    {
        "nombre": "LGIRPC_CDMX.pdf",
        "etiqueta": "LGIRPC CDMX (Ley de Gestión Integral de Riesgos)",
        "urls": [
            "https://paot.org.mx/centro/leyes/df/pdf/2023/LEY_GEST_RIESGO_PROTECC_CIVIL_CDMX_28_04_2023.pdf",
            "https://www.congresocdmx.gob.mx/archivos/legislativas/Ley_Gestion_Integral_Riesgos_Proteccion_Civil_CDMX.pdf",
        ],
        "rango_paginas": None,
    },
    {
        "nombre": "Reglamento_LGIRPC_CDMX.pdf",
        "etiqueta": "Reglamento LGIRPC CDMX",
        "urls": [
            "https://paot.org.mx/centro/reglamentos/df/pdf/2023/RGTO_LEY_GEST_INT_RIES_PROT_CIVIL_15_12_2023.pdf",
            "http://www.aao.gob.mx/LTAIPRC_ALCALDIA/2022/Art124/Fr01/Reglamentos/REGLAMENTO_DE_LA_LEY_DE_GESTION_INTEGRAL_DE_RIESGOS_Y_PROTECCION_CIVIL_DE_LA_CIUDAD_DE_MEXICO.pdf",
        ],
        "rango_paginas": None,
    },
    {
        "nombre": "Reforma_Reglamento_2024.pdf",
        "etiqueta": "Reforma Reglamento LGIRPC CDMX (24-jun-2024)",
        "urls": [
            "https://paot.org.mx/centro/reglamentos/df/pdf/2024/GOCDMX_24_06_2024_RGTP_PRO.pdf",
        ],
        "rango_paginas": None,
    },
    {
        "nombre": "TR_SGIRPC_PIPC_EST_2024.pdf",
        "etiqueta": "TR-SGIRPC-PIPC-EST-002-3-2024 (Términos de Referencia PIPC CDMX)",
        "urls": [
            "https://data.consejeria.cdmx.gob.mx/portal_old/uploads/gacetas/80c4745e5459497c76244f206ad7ebde.pdf",
        ],
        "rango_paginas": (416, 498),
    },
    {
        "nombre": "NOM_002_STPS_2010.pdf",
        "etiqueta": "NOM-002-STPS-2010 (Prevención contra Incendios)",
        "urls": [
            "https://www.stps.gob.mx/bp/secciones/dgsst/normatividad/normas/nom-002.pdf",
            "https://www.uaem.mx/progau/archivos/Marco/NOM-%20MEX/N12.-%20NOM-002-STPS-2010.PDF",
        ],
        "rango_paginas": None,
    },
    {
        "nombre": "NOM_003_SEGOB_2011.pdf",
        "etiqueta": "NOM-003-SEGOB-2011 (Señales y Avisos de PC)",
        "urls": [
            "https://www.gob.mx/cms/uploads/attachment/file/138413/NOM-003-SEGOB-2011.pdf",
            "https://www.cenapred.unam.mx/es/Publicaciones/archivos/248-NORMAOFICIALMEXICANANOM-003-SEGOB-2011,SEALESYAVISOSPARAPROTECCINCIVIL.PDF",
        ],
        "rango_paginas": None,
    },
    {
        "nombre": "NOM_004_SEDG_2004.pdf",
        "etiqueta": "NOM-004-SEDG-2004 (Instalaciones de Gas L.P.)",
        "urls": [
            "https://www.gob.mx/cms/uploads/attachment/file/138730/NOM-004-SEDG-2004.pdf",
            "https://uiet.edu.mx/docs/dptEstadisticaE/NOM/NOM-004-SEDG-2004.pdf",
        ],
        "rango_paginas": None,
    },
    {
        "nombre": "NADF_001_RNAT_2015.pdf",
        "etiqueta": "NADF-001-RNAT-2015 (Poda, Derribo, Trasplante y Restitución de Árboles CDMX)",
        "urls": [
            "https://paot.org.mx/centro/reglamentos/df/pdf/2018/NADF-001.pdf",
            "http://legismex.mty.itesm.mx/estados/ley-df/DF-N-NADF-001-RNAT-2016_04.pdf",
        ],
        # En la Gaceta Oficial CDMX del 01-abr-2016, la NADF-001-RNAT-2015 abarca exactamente de la pág. 8 a la 46
        "rango_paginas": (8, 46),
    },
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}


# =========================================================
# 2. DESCARGA AUTOMÁTICA 8/8 E INDEXACIÓN (CON CACHÉ)
# =========================================================
def limpiar_texto(texto):
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar_bm25(texto):
    return re.findall(r"\w+", texto.lower())


def descargar_pdf_resiliente(url, destino):
    try:
        r = requests.get(url, headers=HEADERS, timeout=25, verify=False)
        if r.status_code == 200 and r.content.lstrip()[:4] == b"%PDF" and len(r.content) > 10000:
            with open(destino, "wb") as f:
                f.write(r.content)
            return True
    except Exception:
        pass

    try:
        r = cffi_requests.get(url, impersonate="chrome124", timeout=25, verify=False)
        if r.status_code == 200 and r.content.lstrip()[:4] == b"%PDF" and len(r.content) > 10000:
            with open(destino, "wb") as f:
                f.write(r.content)
            return True
    except Exception:
        pass

    try:
        api = requests.get(f"https://archive.org/wayback/available?url={url}", timeout=20).json()
        snap = api.get("archived_snapshots", {}).get("closest", {})
        if snap.get("available") and snap.get("url"):
            raw_url = re.sub(r"(/web/\d+)/", r"\1id_/", snap["url"])
            r = requests.get(raw_url, timeout=40)
            if r.status_code == 200 and r.content.lstrip()[:4] == b"%PDF" and len(r.content) > 10000:
                with open(destino, "wb") as f:
                    f.write(r.content)
                return True
    except Exception:
        pass

    return False


def extraer_chunks_pdf(ruta_pdf, etiqueta, rango_paginas=None, chunk_size=900, overlap=180):
    doc = pymupdf.open(ruta_pdf)
    total_pags = len(doc)
    inicio = (rango_paginas[0] - 1) if rango_paginas else 0
    fin = min(rango_paginas[1], total_pags) if rango_paginas else total_pags

    chunks = []
    ultimo_articulo = "General / Encabezado"

    for num_pag in range(inicio, fin):
        texto = limpiar_texto(doc[num_pag].get_text("text"))
        if len(texto) < 40:
            continue

        matches_art = re.findall(
            r"(?:Artículo|ARTÍCULO|Art\.)\s+\d+[A-Za-z\sBIS TER QUATER]*|(?:\b\d+\.\d+(?:\.\d+)?\b)",
            texto,
        )
        if matches_art:
            ultimo_articulo = matches_art[0].strip()

        start = 0
        while start < len(texto):
            end = start + chunk_size
            fragmento = texto[start:end]
            art_local = re.findall(
                r"(?:Artículo|ARTÍCULO|Art\.)\s+\d+(?:\s+(?:BIS|TER|QUATER))?",
                fragmento,
            )
            ref_art = art_local[0].strip() if art_local else ultimo_articulo
            chunks.append(
                {
                    "texto": fragmento,
                    "fuente": etiqueta,
                    "pagina": num_pag + 1,
                    "referencia": ref_art,
                }
            )
            if end >= len(texto):
                break
            start += chunk_size - overlap
    doc.close()
    return chunks


@st.cache_resource(show_spinner="📚 Descargando e indexando normativa oficial CDMX, NOMs y NADF...")
def cargar_motor_normativo():
    docs_activos = []
    for doc in DOCUMENTOS_OFICIALES:
        destino = os.path.join(CORPUS_DIR, doc["nombre"])
        if os.path.exists(destino) and os.path.getsize(destino) > 10000:
            item = doc.copy()
            item["ruta"] = destino
            docs_activos.append(item)
            continue

        for url in doc["urls"]:
            if descargar_pdf_resiliente(url, destino):
                item = doc.copy()
                item["ruta"] = destino
                docs_activos.append(item)
                break

    norma_chunks = []
    for d in docs_activos:
        norma_chunks.extend(extraer_chunks_pdf(d["ruta"], d["etiqueta"], d["rango_paginas"]))

    textos_index = [f"{c['fuente']} {c['referencia']} {c['texto']}" for c in norma_chunks]
    bm25 = BM25Okapi([tokenizar_bm25(t) for t in textos_index]) if norma_chunks else None

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True)
    matriz_tfidf = tfidf.fit_transform(textos_index) if norma_chunks else None

    return docs_activos, norma_chunks, bm25, tfidf, matriz_tfidf


docs_activos, norma_chunks, bm25, tfidf, matriz_tfidf = cargar_motor_normativo()


# =========================================================
# 3. BÚSQUEDA HÍBRIDA + RERANKING SEMÁNTICO
# =========================================================
def rerank_semantico_gemini(consulta, candidatos):
    if client is None or not candidatos:
        return None
    try:
        textos = [consulta] + [f"{c['fuente']} {c['referencia']}. {c['texto']}" for c in candidatos]
        resp = client.models.embed_content(
            model="gemini-embedding-001",
            contents=textos,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        vecs = np.array([e.values for e in resp.embeddings], dtype="float32")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
        vecs = vecs / norms
        sims = np.dot(vecs[1:], vecs[0])
        return [float(s) for s in sims]
    except Exception:
        return None


def buscar_hibrido_normativa(consulta, top_k_final=5, usar_rerank_api=True):
    if not norma_chunks or bm25 is None:
        return [], False

    scores_bm25 = bm25.get_scores(tokenizar_bm25(consulta))
    idx_bm25 = np.argsort(scores_bm25)[::-1][:20]

    q_vec = tfidf.transform([consulta])
    scores_tfidf = cosine_similarity(q_vec, matriz_tfidf).flatten()
    idx_tfidf = np.argsort(scores_tfidf)[::-1][:20]

    rrf_scores = {}
    for rank, idx in enumerate(idx_bm25):
        if scores_bm25[idx] > 0:
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (60 + rank)
    for rank, idx in enumerate(idx_tfidf):
        if scores_tfidf[idx] > 0:
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (60 + rank)

    if not rrf_scores:
        return [], False

    candidatos_idx = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:16]
    candidatos = [norma_chunks[i] for i in candidatos_idx]

    sims_sem = rerank_semantico_gemini(consulta, candidatos) if usar_rerank_api else None
    resultados = []
    if sims_sem is not None:
        for c, sim, idx in zip(candidatos, sims_sem, candidatos_idx):
            item = c.copy()
            item["score"] = sim
            item["tfidf"] = float(scores_tfidf[idx])
            resultados.append(item)
        resultados.sort(key=lambda x: x["score"], reverse=True)
        top_res = resultados[:top_k_final]
        hay_sustento = len(top_res) > 0 and top_res[0]["score"] >= 0.56
    else:
        for c, idx in zip(candidatos, candidatos_idx):
            item = c.copy()
            item["score"] = float(scores_tfidf[idx])
            resultados.append(item)
        resultados.sort(key=lambda x: x["score"], reverse=True)
        top_res = resultados[:top_k_final]
        hay_sustento = len(top_res) > 0 and top_res[0]["score"] >= 0.08

    return top_res, hay_sustento


# =========================================================
# 4. LLAMADA A GEMINI API (CON FALLBACK AUTOMÁTICO)
# =========================================================
def llamar_gemini(sys_prompt, user_prompt, json_mode=False, max_tokens=None):
    if client is None:
        raise RuntimeError(
            "Falta configurar GEMINI_API_KEY en Settings → Secrets de Streamlit Community Cloud."
        )

    ultimo_error = None
    for modelo in MODELOS_GEMINI:
        try:
            cfg = {
                "system_instruction": sys_prompt,
                "temperature": 0.0,
                "max_output_tokens": max_tokens or (2600 if json_mode else 1000),
            }
            if json_mode:
                cfg["response_mime_type"] = "application/json"

            resp = client.models.generate_content(
                model=modelo,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg),
            )
            return resp.text.strip(), modelo
        except Exception as e:
            ultimo_error = f"{modelo}: {e}"
            continue

    raise RuntimeError(f"No se pudo obtener respuesta de Gemini. Último error: {ultimo_error}")


def parsear_json_seguro(raw_text):
    limpio = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
    return json.loads(limpio)


# =========================================================
# 5. MODO 1: CONSULTA NORMATIVA ESTRICTA
# =========================================================
def consultar_normativa_estricta(pregunta):
    resultados, hay_sustento = buscar_hibrido_normativa(pregunta, top_k_final=5, usar_rerank_api=True)
    if not hay_sustento:
        return (
            "🚫 **ABSTENCIÓN AUTOMÁTICA (Sin sustento documental suficiente)**\n\n"
            "No se encontraron artículos o numerales con relevancia suficiente dentro del corpus oficial cargado "
            "para responder con certeza legal. Verifica si el tema corresponde a otra normativa fuera de Protección Civil CDMX."
        )

    contexto = ""
    fuentes_md = "\n\n---\n### 📌 Evidencia recuperada (citas verificables)\n"
    for i, r in enumerate(resultados, 1):
        contexto += f"[FUENTE {i}] Documento: {r['fuente']} | Ref: {r['referencia']} | Pág: {r['pagina']}\nTexto: {r['texto']}\n\n"
        fuentes_md += f"- **[{i}] {r['fuente']}** — `{r['referencia']}`, pág. {r['pagina']} *(relevancia: {r['score']:.2f})*\n"

    sys_prompt = (
        "Eres un Auditor Normativo Estricto de Protección Civil en la Ciudad de México (Alcaldía Iztapalapa). "
        "REGLAS INQUEBRANTABLES:\n"
        "1. Responde ÚNICAMENTE usando la información explícita en las FUENTES proporcionadas.\n"
        "2. Si las fuentes no responden exactamente la pregunta, responde literalmente: 'NO HAY SUSTENTO SUFICIENTE EN EL CORPUS CONSULTADO'.\n"
        "3. Cita siempre el documento, artículo/numeral y número de página exacto entre corchetes, por ejemplo: [NOM-002-STPS-2010 | Pág. 8] o [NADF-001-RNAT-2015 | Pág. 25].\n"
        "4. Incluye al menos una cita textual breve entre comillas extraída directamente de las fuentes.\n"
        "5. Redacta en formato técnico claro: a) Sustento normativo exacto, b) Criterio de cumplimiento / medida correctiva."
    )
    user_prompt = f"CONSULTA DEL ANALISTA:\n{pregunta}\n\nFUENTES OFICIALES RECUPERADAS:\n{contexto}"
    respuesta, modelo_usado = llamar_gemini(sys_prompt, user_prompt, json_mode=False)
    return f"{respuesta}{fuentes_md}\n*Motor generativo: `{modelo_usado}` (temperatura 0.0)*"


# =========================================================
# 6. ROUTER INTELIGENTE + AUDITORÍA DUAL (PIPC / EVALUACIÓN DE RIESGO)
# =========================================================
REQUISITOS_PIPC = [
    {
        "rubro": "1. Datos Generales y Clasificación de Riesgo",
        "query_norma": "clasificación nivel de riesgo bajo mediano alto obligado a elaborar Programa Interno Protección Civil",
        "query_pipc": "datos generales razón social giro superficie aforo clasificación nivel de riesgo mediano alto",
    },
    {
        "rubro": "2. Unidad Interna de Protección Civil (UIPC) y Brigadas",
        "query_norma": "integración acta constitutiva Unidad Interna de Protección Civil brigadas evacuación incendios primeros auxilios",
        "query_pipc": "acta constitutiva unidad interna protección civil brigadas responsables nombres integrantes",
    },
    {
        "rubro": "3. Prevención y Combate de Incendios (NOM-002-STPS)",
        "query_norma": "extintores cada 200 metros cuadrados mantenimiento anual rutas evacuación 40 metros NOM-002-STPS-2010",
        "query_pipc": "extintores polvo químico seco PQS recarga vigencia póliza mantenimiento detectores humo rutas evacuación",
    },
    {
        "rubro": "4. Señalización y Avisos (NOM-003-SEGOB)",
        "query_norma": "señales informativas precaución prohibición obligación protección civil NOM-003-SEGOB-2011",
        "query_pipc": "señalización ruta evacuación punto reunión salida emergencia extintor zona menor riesgo NOM-003",
    },
    {
        "rubro": "5. Instalaciones de Gas L.P. (NOM-004-SEDG)",
        "query_norma": "instalaciones aprovechamiento gas LP recipientes tuberías dictamen hermeticidad NOM-004-SEDG-2004",
        "query_pipc": "gas LP tanque estacionario cilindros dictamen unidad verificación tuberías regulador válvulas",
    },
    {
        "rubro": "6. Capacitación y Simulacros",
        "query_norma": "simulacros anuales capacitación brigadas constancias programa anual Protección Civil CDMX",
        "query_pipc": "programa capacitación constancias brigadistas calendario simulacros hipótesis evaluación tiempos",
    },
    {
        "rubro": "7. Carta de Responsabilidad / Corresponsabilidad ROPC",
        "query_norma": "carta de responsabilidad corresponsabilidad Responsable Oficial de Protección Civil ROPC registro vigente",
        "query_pipc": "carta responsabilidad corresponsabilidad ROPC registro número firma representante legal vigencia",
    },
]

RUBROS_EVALUACION_RIESGO = [
    "1. Identificación del Folio y Fundamentación Legal (LGIRPC / Reglamento / NADF)",
    "2. Metodología, Coordenadas GPS y Evidencia de Campo (Mapas y Fotos)",
    "3. Caracterización Geotécnica, Sísmica, Ambiental y Cuadros de Exposición",
    "4. Congruencia Técnica entre Hallazgos y Opinión de Riesgo",
    "5. Medidas Preventivas, Canalización a Dependencias y Seguimiento",
    "6. Control de Calidad Editorial, Errores de Copy-Paste y Formalidades",
]


def clasificar_documento(paginas_texto):
    """Clasifica automáticamente el PDF para aplicar el checklist correcto y evitar observaciones absurdas."""
    muestra = ""
    for p in paginas_texto[:3]:
        muestra += f"[Pág. {p['pagina']}]: {p['texto'][:1200]}\n"
    if len(paginas_texto) > 3:
        muestra += f"[Última pág. {paginas_texto[-1]['pagina']}]: {paginas_texto[-1]['texto'][:1000]}\n"

    sys_cls = (
        "Eres un clasificador estricto de documentos de Protección Civil en la Ciudad de México. "
        "Analiza el extracto del documento y clasifícalo en UNA de estas tres categorías exactas:\n"
        '- "PIPC": Programa Interno de Protección Civil de un establecimiento, escuela, bodega, empresa u hospital '
        "(trata sobre UIPC, brigadas, extintores, simulacros, señalización interna, ROPC).\n"
        '- "EVALUACION_RIESGO": Evaluación técnica, opinión técnica de riesgo, inspección de campo o dictamen de Protección Civil '
        "(por ejemplo: socavón, grieta, hundimiento, subsidencia, árbol en riesgo, poda/derribo, talud, barda, fuga, inmueble dañado, oficio DEPC/JUDTER).\n"
        '- "OTRO": Cualquier documento ajeno a las dos categorías anteriores.\n'
        'Devuelve ÚNICAMENTE un objeto JSON válido con las claves: '
        '"tipo" ("PIPC" | "EVALUACION_RIESGO" | "OTRO"), '
        '"descripcion_corta" (1 frase clara describiendo qué es exactamente el documento) y '
        '"subtipo_riesgo" (ej. "Socavón / Hundimiento vial", "Árbol en riesgo / NADF-001", "PIPC Mediano Riesgo", o "No aplica").'
    )
    raw, modelo = llamar_gemini(sys_cls, muestra, json_mode=True, max_tokens=250)
    data = parsear_json_seguro(raw)
    return (
        str(data.get("tipo", "OTRO")).strip().upper(),
        str(data.get("descripcion_corta", "Documento técnico")).strip(),
        str(data.get("subtipo_riesgo", "General")).strip(),
        modelo,
    )


def extraer_paginas_pdf(pdf_bytes):
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    paginas_texto = []
    paginas_visuales = []
    for i, page in enumerate(doc):
        txt = limpiar_texto(page.get_text("text"))
        if len(txt) < 60:
            paginas_visuales.append(i + 1)
        else:
            paginas_texto.append({"pagina": i + 1, "texto": txt})
    total_pags = len(doc)
    doc.close()
    return total_pags, paginas_texto, paginas_visuales


def auditar_como_pipc(paginas_texto):
    chunks_pipc = []
    for p in paginas_texto:
        txt = p["texto"]
        for s in range(0, len(txt), 750):
            chunks_pipc.append({"pagina": p["pagina"], "texto": txt[s : s + 900]})

    vec_pipc = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    mat_pipc = vec_pipc.fit_transform([c["texto"] for c in chunks_pipc])

    bloques_auditoria = []
    pags_por_rubro = {}
    fallback_norma = {}

    for req in REQUISITOS_PIPC:
        norma_res, _ = buscar_hibrido_normativa(req["query_norma"], top_k_final=2, usar_rerank_api=False)
        txt_norma = "\n".join(
            [f"({n['fuente']}, {n['referencia']}, pág. {n['pagina']}): {n['texto'][:420]}" for n in norma_res]
        )
        fallback_norma[req["rubro"]] = norma_res[0]["fuente"] if norma_res else "N/A"

        q_p = vec_pipc.transform([req["query_pipc"]])
        sims = cosine_similarity(q_p, mat_pipc).flatten()
        top_idx = np.argsort(sims)[::-1][:3]

        evidencia_pipc = []
        pags_detectadas = []
        for idx_p in top_idx:
            if sims[idx_p] > 0.04:
                evidencia_pipc.append(f"[PIPC Pág. {chunks_pipc[idx_p]['pagina']}]: {chunks_pipc[idx_p]['texto'][:480]}")
                pags_detectadas.append(str(chunks_pipc[idx_p]["pagina"]))

        pags_por_rubro[req["rubro"]] = ", ".join(sorted(set(pags_detectadas))) if pags_detectadas else "No detectado"
        txt_pipc = "\n".join(evidencia_pipc) if evidencia_pipc else "NO SE ENCONTRÓ MENCIÓN EN EL EXPEDIENTE DEL PIPC."

        bloques_auditoria.append(
            f"=== RUBRO: {req['rubro']} ===\n"
            f"NORMATIVA OFICIAL:\n{txt_norma}\n"
            f"EVIDENCIA EN PIPC:\n{txt_pipc}\n"
        )

    fecha_hoy = datetime.now().strftime("%Y-%m-%d")
    sys_audit = (
        "Eres un Auditor Técnico Estricto de Programas Internos de Protección Civil (PIPC) en CDMX. "
        "Evalúa CADA UNO de los 7 rubros proporcionados comparando la EVIDENCIA EN PIPC contra la NORMATIVA OFICIAL. "
        "No inventes datos que no estén en el texto. Revisa con rigor si las fechas de recarga, constancias o dictámenes "
        f"están vencidos respecto a la fecha actual ({fecha_hoy}). "
        "Devuelve ÚNICAMENTE un arreglo JSON válido con 7 objetos, cada uno con las claves exactas: "
        '"rubro", "estatus" (solo "CUMPLE", "PARCIAL / VENCIDO" o "FALTANTE"), '
        '"hallazgo" (máximo 2 líneas citando pág. del PIPC y fechas si aplica) y '
        '"base_legal" (documento y artículo/numeral exacto de la normativa proporcionada).'
    )

    raw_json, modelo_usado = llamar_gemini(sys_audit, "\n\n".join(bloques_auditoria), json_mode=True)
    datos = parsear_json_seguro(raw_json)
    if isinstance(datos, dict):
        datos = next((v for v in datos.values() if isinstance(v, list)), [])

    filas = []
    for i, req in enumerate(REQUISITOS_PIPC):
        item = datos[i] if i < len(datos) and isinstance(datos[i], dict) else {}
        filas.append(
            {
                "Rubro Auditado": req["rubro"],
                "Estatus": str(item.get("estatus", "REVISAR")).strip(),
                "Págs.": pags_por_rubro.get(req["rubro"], "No detectado"),
                "Hallazgo Técnico": str(item.get("hallazgo", "Sin detalle")).strip(),
                "Fundamento / Referencia": str(item.get("base_legal", fallback_norma[req["rubro"]])).strip(),
            }
        )
    return pd.DataFrame(filas), modelo_usado


def auditar_como_evaluacion_riesgo(paginas_texto, subtipo_riesgo):
    """Audita Evaluaciones / Opiniones Técnicas de Riesgo (socavones, grietas, arbolado NADF-001, taludes, inmuebles)."""
    texto_completo = ""
    for p in paginas_texto:
        bloque = f"\n--- PÁGINA {p['pagina']} ---\n{p['texto']}\n"
        if len(texto_completo) + len(bloque) <= 22000:
            texto_completo += bloque

    # Detectar si hay arbolado involucrado para incorporar automáticamente la NADF-001-RNAT-2015
    hay_arbol = any(
        pal in texto_completo.lower()
        for pal in ["árbol", "arbol", "arbóreo", "arboreo", "poda", "derribo", "raíz", "raiz", "radicular", "ficus", "tocón", "copa"]
    )
    consulta_norma = (
        f"evaluación de riesgo opinión técnica dictamen medidas preventivas mitigación "
        f"atribuciones alcaldía protección civil {subtipo_riesgo} artículo 14 15 18 19 97 108 149 150 213"
    )
    norma_res, _ = buscar_hibrido_normativa(consulta_norma, top_k_final=4, usar_rerank_api=False)

    if hay_arbol:
        arbol_res, _ = buscar_hibrido_normativa(
            "NADF-001-RNAT-2015 poda derribo trasplante raíces riesgo afectación infraestructura dictamen técnico",
            top_k_final=3,
            usar_rerank_api=False,
        )
        norma_res.extend(arbol_res)

    txt_norma = "\n".join(
        [f"[{n['fuente']} | {n['referencia']} | Pág. {n['pagina']}]: {n['texto'][:450]}" for n in norma_res]
    )

    nota_arbol_prompt = (
        "IMPORTANTE: El documento menciona elementos arbóreos o raíces; verifica si aplica citar o canalizar "
        "bajo la norma ambiental NADF-001-RNAT-2015 (dictamen técnico de poda de raíces, poda o derribo por riesgo/afectación a infraestructura).\n"
        if hay_arbol
        else ""
    )

    sys_eval = (
        "Eres un Revisor Técnico Senior de Evaluaciones y Opiniones de Riesgo de la Dirección Ejecutiva de Protección Civil "
        "en la Alcaldía Iztapalapa (CDMX). "
        "NO pidas requisitos de PIPC de establecimientos (NO pidas extintores, Gas LP, brigadas ni ROPC salvo que el incidente trate de eso). "
        f"{nota_arbol_prompt}"
        "Evalúa rigurosamente el documento técnico de campo en EXACTAMENTE los 6 rubros solicitados:\n"
        "1. Identificación del Folio y Fundamentación Legal (LGIRPC / Reglamento / NADF): verifica oficio, folio, fecha y si los artículos citados corresponden al marco legal de PC CDMX (y NADF-001-RNAT-2015 si hay arbolado en riesgo o afectando infraestructura).\n"
        "2. Metodología, Coordenadas GPS y Evidencia de Campo (Mapas y Fotos): verifica metodología, coordenadas, dimensiones/mediciones cuantitativas, mapas y anexo fotográfico.\n"
        "3. Caracterización Geotécnica, Sísmica, Ambiental y Cuadros de Exposición: verifica zonificación geotécnica/sísmica, subsidencia, especie/estado del arbolado si aplica y cuadros de exposición (naturales y antropogénicos).\n"
        "4. Congruencia Técnica entre Hallazgos y Opinión de Riesgo: analiza de forma CRÍTICA si la clasificación final (Riesgo Bajo/Medio/Alto) es técnicamente coherente con las mediciones y riesgos detectados (ej. cavidades no inspeccionadas internamente, cercanía a grietas, fugas de drenaje, inclinación/raíces o inestabilidad).\n"
        "5. Medidas Preventivas, Canalización a Dependencias y Seguimiento: verifica que las medidas asignen responsabilidades claras a las áreas competentes (Obras, Servicios Urbanos, Riesgo Geológico, Medio Ambiente/Parques y Jardines si hay árbol, Territorial), señalización preventiva y contacto de emergencia.\n"
        "6. Control de Calidad Editorial, Errores de Copy-Paste y Formalidades: busca activamente errores de copia-pega (ej. llamar 'Unidad Habitacional' a una calle o casa), errores tipográficos técnicos (ej. 'agravamientos' en vez de 'agrietamientos', nombres mal escritos en mapas), firmas, C.C.P. y aviso de privacidad.\n\n"
        "Devuelve ÚNICAMENTE un arreglo JSON válido con 6 objetos (en el mismo orden exacto), cada uno con las claves:\n"
        '- "rubro": nombre exacto del rubro\n'
        '- "estatus": solo "CORRECTO", "OBSERVACIÓN / MEJORAR" o "FALTANTE / CRÍTICO"\n'
        '- "paginas": páginas del documento donde aparece la evidencia (ej. "1, 2, 6")\n'
        '- "hallazgo": observación técnica concreta y útil (máximo 3 líneas, citando fragmentos literales si detectas errores o incongruencias)\n'
        '- "referencia": artículo de la LGIRPC/Reglamento/NADF-001 recuperado o criterio técnico aplicable.'
    )

    user_eval = (
        f"TIPO DE FENÓMENO DETECTADO: {subtipo_riesgo}\n\n"
        f"--- REFERENCIA NORMATIVA RECUPERADA DEL CORPUS OFICIAL ---\n{txt_norma}\n\n"
        f"--- TEXTO COMPLETO EXTRAÍDO DEL DOCUMENTO A AUDITAR ---\n{texto_completo}"
    )

    raw_json, modelo_usado = llamar_gemini(sys_eval, user_eval, json_mode=True, max_tokens=2800)
    datos = parsear_json_seguro(raw_json)
    if isinstance(datos, dict):
        datos = next((v for v in datos.values() if isinstance(v, list)), [])

    filas = []
    for i, rubro in enumerate(RUBROS_EVALUACION_RIESGO):
        item = datos[i] if i < len(datos) and isinstance(datos[i], dict) else {}
        filas.append(
            {
                "Rubro Auditado": rubro,
                "Estatus": str(item.get("estatus", "REVISAR")).strip(),
                "Págs.": str(item.get("paginas", "General")).strip(),
                "Hallazgo Técnico / Observación": str(item.get("hallazgo", "Sin detalle")).strip(),
                "Fundamento / Criterio": str(item.get("referencia", "LGIRPC CDMX / NADF-001 / Criterio Técnico")).strip(),
            }
        )
    return pd.DataFrame(filas), modelo_usado


def crear_pipc_sintetico_bytes():
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_textbox(
        pymupdf.Rect(50, 50, 550, 750),
        (
            "PROGRAMA INTERNO DE PROTECCION CIVIL (DOCUMENTO SINTETICO DE PRUEBA)\n\n"
            "1. DATOS GENERALES DEL ESTABLECIMIENTO\n"
            "Razon Social: Abarrotes y Bodega Oriente S.A. de C.V. (Ficticio)\n"
            "Ubicacion: Alcaldia Iztapalapa, Ciudad de Mexico.\n"
            "Superficie construida: 420 m2. Aforo maximo: 65 personas.\n"
            "Clasificacion de riesgo: Mediano Riesgo conforme a cuestionario de la SGIRPC.\n\n"
            "2. UNIDAD INTERNA DE PROTECCION CIVIL (UIPC)\n"
            "Se cuenta con Acta Constitutiva de la UIPC integrada por Coordinador General y "
            "brigadas de Evacuacion, Primeros Auxilios y Prevencion y Combate de Incendios (6 brigadistas).\n\n"
            "3. EQUIPO CONTRA INCENDIO\n"
            "El inmueble cuenta con 2 extintores de Polvo Quimico Seco (PQS) de 4.5 kg ubicados en bodega y caja.\n"
            "Ultima fecha de recarga y mantenimiento registrada en factura anexa: 10 de enero de 2024 (VIGENCIA ANUAL).\n"
            "Distancia maxima a ruta de evacuacion: 28 metros, libre de obstaculos."
        ),
        fontsize=11,
        fontname="helv",
    )
    p2 = doc.new_page()
    p2.insert_textbox(
        pymupdf.Rect(50, 50, 550, 750),
        (
            "4. SENALIZACION DE PROTECCION CIVIL\n"
            "Se instalaron senales fotoluminiscentes de Ruta de Evacuacion, Salida de Emergencia, "
            "Punto de Reunion exterior, Zona de Menor Riesgo y ubicacion de Extintor conforme a NOM-003-SEGOB-2011.\n\n"
            "5. CAPACITACION Y SIMULACROS\n"
            "Se programa un simulacro anual de sismo en septiembre. No se anexan constancias vigentes de "
            "capacitacion de las brigadas de combate contra incendios.\n\n"
            "NOTA: El inmueble cuenta con cocina para empleados con tanque de Gas LP de 300 litros en azotea, "
            "pero el dictamen de hermeticidad y cumplimiento de gas se encuentra en tramite.\n"
            "No se incluye Carta de Corresponsabilidad firmada por ROPC en esta entrega."
        ),
        fontsize=11,
        fontname="helv",
    )
    p3 = doc.new_page()
    p3.insert_textbox(pymupdf.Rect(50, 50, 550, 100), "ANEXO PLANO", fontsize=11, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


# =========================================================
# 7. INTERFAZ STREAMLIT (AUDITOR INTELIGENTE DUAL)
# =========================================================
st.title("🛡️ Auditor Normativo y Técnico Inteligente (RAG Verificable)")
st.caption("Protección Civil CDMX / Alcaldía Iztapalapa · Clasificador Automático + Motor Híbrido (BM25 + TF-IDF + Gemini API)")

with st.expander(f"📚 Corpus oficial activo ({len(docs_activos)}/{len(DOCUMENTOS_OFICIALES)} documentos · {len(norma_chunks)} fragmentos)", expanded=False):
    for d in docs_activos:
        st.markdown(f"- ✅ **{d['etiqueta']}**")
    st.caption("Última verificación normativa: Diciembre 2026")

if not API_KEY:
    st.error("⚠️ Falta configurar `GEMINI_API_KEY` en **Settings → Secrets** de Streamlit Community Cloud.")

tab1, tab2 = st.tabs(["📋 Auditar Documento (PIPC o Evaluación de Riesgo)", "⚖️ Consulta Normativa Estricta"])

with tab1:
    st.write(
        "Sube un **PIPC de establecimiento** o una **Evaluación / Opinión Técnica de Riesgo** (socavón, grieta, "
        "hundimiento, árbol en riesgo, talud, inmueble). El sistema detecta automáticamente qué tipo de documento es y aplica la matriz correcta."
    )
    st.caption("🔒 *Buenas prácticas (LGPDPPSO): Para pruebas con documentos reales, evita incluir teléfonos o datos personales sensibles de ciudadanos.*")

    modo_sel = st.radio(
        "Modo de auditoría:",
        [
            "🤖 Auto-detectar tipo de documento (Recomendado)",
            "🏢 Forzar modo PIPC (Establecimiento / Inmueble)",
            "🌍 Forzar modo Evaluación / Opinión Técnica de Riesgo (Campo)",
        ],
        horizontal=True,
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        archivo = st.file_uploader("Subir PDF (PIPC u Oficio de Evaluación Técnica)", type=["pdf"])
    with col2:
        st.write("")
        st.write("")
        btn_auditar = st.button("🔍 Auditar PDF Subido", type="primary", use_container_width=True)
        btn_prueba = st.button("🧪 Probar con PIPC Sintético", use_container_width=True)

    pdf_a_procesar = None
    forzar_prueba = False
    if btn_auditar:
        if archivo is None:
            st.warning("Primero sube un archivo PDF o usa el botón de PIPC Sintético.")
        else:
            pdf_a_procesar = archivo.read()
    elif btn_prueba:
        pdf_a_procesar = crear_pipc_sintetico_bytes()
        forzar_prueba = True

    if pdf_a_procesar is not None:
        with st.spinner("🔎 Identificando tipo de documento y cruzando contra normativa oficial..."):
            try:
                total_pags, paginas_texto, paginas_visuales = extraer_paginas_pdf(pdf_a_procesar)

                if not paginas_texto:
                    st.error(
                        f"🚨 **REVISIÓN MANUAL OBLIGATORIA**: El PDF ({total_pags} páginas) está completamente escaneado "
                        "como imagen sin texto seleccionable. Aplica OCR antes de auditar automáticamente."
                    )
                else:
                    # Paso 1: Clasificador automático (Router)
                    if forzar_prueba or "Forzar modo PIPC" in modo_sel:
                        tipo_doc = "PIPC"
                        desc_doc = "Programa Interno de Protección Civil (PIPC)"
                        subtipo = "Establecimiento / Inmueble"
                    elif "Forzar modo Evaluación" in modo_sel:
                        tipo_doc = "EVALUACION_RIESGO"
                        desc_doc = "Evaluación / Opinión Técnica de Riesgo en campo"
                        subtipo = "Inspección de riesgo en campo"
                    else:
                        tipo_doc, desc_doc, subtipo, _ = clasificar_documento(paginas_texto)

                    # Banner de clasificación detectada
                    if tipo_doc == "PIPC":
                        st.success(f"🏷️ **Documento detectado: PIPC (Programa Interno de Protección Civil)** — *{desc_doc}*")
                        df_res, modelo_usado = auditar_como_pipc(paginas_texto)
                        titulo_rep = f"📋 Matriz de Cumplimiento PIPC ({total_pags} páginas analizadas)"
                    elif tipo_doc == "EVALUACION_RIESGO":
                        st.info(f"🏷️ **Documento detectado: Evaluación / Opinión Técnica de Riesgo ({subtipo})** — *{desc_doc}*")
                        df_res, modelo_usado = auditar_como_evaluacion_riesgo(paginas_texto, subtipo)
                        titulo_rep = f"🌍 Control de Calidad — Evaluación Técnica de Riesgo ({total_pags} páginas analizadas)"
                    else:
                        st.warning(
                            f"🚫 **DOCUMENTO FUERA DE ALCANCE AUTOMÁTICO**\n\n"
                            f"**Detectado como:** {desc_doc}.\n\n"
                            "Para evitar observaciones erróneas o absurdas, el auditor se detuvo porque este archivo no "
                            "corresponde a un **PIPC** ni a una **Evaluación Técnica de Riesgo de Protección Civil**. "
                            "Si consideras que sí lo es, selecciona manualmente el modo correcto arriba."
                        )
                        df_res = None

                    if df_res is not None:
                        st.subheader(titulo_rep)
                        if paginas_visuales:
                            st.warning(
                                f"ℹ️ **PÁGINAS VISUALES / SIN TEXTO SELECCIONABLE:** `{paginas_visuales}` "
                                "(posibles mapas, anexos fotográficos o escaneos — requieren inspección visual del analista)."
                            )
                        else:
                            st.success("✅ Todas las páginas contienen texto digital legible.")

                        st.dataframe(df_res, use_container_width=True, hide_index=True)
                        st.info(
                            f"💡 *Control humano (Human-in-the-Loop): Pre-dictamen técnico generado con `{modelo_usado}`. "
                            "La resolución administrativa oficial requiere validación y firma del analista de Protección Civil.*"
                        )
            except Exception as e:
                st.error(f"⚠️ Error al ejecutar la auditoría: {e}")

with tab2:
    st.write("Escribe un hallazgo de campo o duda jurídica. El sistema responderá **solo con base en la normativa oficial cargada**.")
    ejemplos = [
        "¿Qué requisitos establece la NOM-002-STPS-2010 sobre la cantidad de extintores por superficie y distancia máxima a la ruta de evacuación?",
        "¿Cuándo está obligado un establecimiento mercantil o industria en CDMX a contar con Dictamen Técnico de prevención de incendios de Bomberos?",
        "¿Qué distancia mínima debe existir entre la boca de toma de Gas LP y una flama o fuente de ignición según la NOM-004-SEDG-2004?",
        "¿Qué criterios establece la NADF-001-RNAT-2015 para autorizar el derribo o poda de raíces de un árbol por riesgo o afectación a infraestructura?",
        "¿Cuál es la multa por estacionarse en doble fila en Monterrey?",
    ]
    ej_col = st.selectbox("O elige una consulta de ejemplo:", ["(Escribir mi propia consulta)"] + ejemplos)
    valor_inicial = "" if ej_col == "(Escribir mi propia consulta)" else ej_col

    pregunta = st.text_area(
        "Consulta técnica o hallazgo de inspección",
        value=valor_inicial,
        placeholder="Ej. ¿Qué requisitos pide la NADF-001-RNAT-2015 para derribar un árbol de alto riesgo?",
        height=100,
    )
    if st.button("⚖️ Consultar Normativa", type="primary"):
        if not pregunta.strip():
            st.warning("Escribe una consulta antes de buscar.")
        else:
            with st.spinner("🔎 Buscando artículos y verificando sustento legal..."):
                try:
                    st.markdown(consultar_normativa_estricta(pregunta))
                except Exception as e:
                    st.error(f"⚠️ Error de conexión con la API: {e}")
