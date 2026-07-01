"""
app.py — Fluxo B: Motor de Inferência + Interface Streamlit
RAG do Manual do Aluno — BCC/UFRJ

Responsabilidades:
  1. Carregar a base vetorial ChromaDB gerada pelo ingest.py
  2. Receber a pergunta do usuário via interface de chat
  3. Buscar os top-3 chunks mais relevantes no ChromaDB
  4. Montar um prompt restritivo e enviar ao Gemini 1.5 Flash
  5. Exibir a resposta com rastreabilidade de fontes (página)
  6. Exibir painel lateral com logs de latência e chunks brutos

Execução:
    streamlit run app.py
"""

import os
import time

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

# ─────────────────────────────────────────────
# Configurações — devem ser idênticas ao ingest.py
# ─────────────────────────────────────────────

EMBEDDING_MODEL   = "models/gemini-embedding-001"
LLM_MODEL         = "gemini-2.5-flash"
CHROMA_COLLECTION = "manual_bcc_ufrj"
CHROMA_DIR        = "./chroma_db"
TOP_K             = 3       # chunks recuperados por consulta
SCORE_THRESHOLD   = 1.2     # distância máxima para considerar resposta relevante

# Prompt do sistema — instrui o Gemini a responder APENAS com base no contexto
SYSTEM_PROMPT = """Você é um assistente virtual especializado no Manual do Aluno do
Bacharelado em Ciência da Computação (BCC) da UFRJ.

Regras obrigatórias:
1. Responda SOMENTE com base nos trechos do manual fornecidos abaixo no contexto.
2. Se a resposta não estiver nos trechos, diga exatamente:
   "Desculpe, o Manual do Aluno do BCC não contém informações sobre este tópico."
3. Nunca invente informações, datas, nomes ou regras que não estejam nos trechos.
4. Seja claro, objetivo e use linguagem acessível para estudantes universitários.
5. Quando citar uma informação, mencione a página do manual de onde veio.

Contexto extraído do Manual do Aluno:
{contexto}"""


# ─────────────────────────────────────────────
# Inicialização dos recursos (cacheada)
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Carregando base de conhecimento...")
def carregar_recursos():
    """
    Carrega a chave de API, o modelo de embeddings, o ChromaDB e o LLM.
    O @st.cache_resource garante que isso roda apenas UMA vez por sessão,
    evitando reconexões desnecessárias a cada interação do usuário.
    """
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        st.error(
            "❌ GOOGLE_API_KEY não encontrada. "
            "Crie um arquivo .env na raiz do projeto com sua chave."
        )
        st.stop()

    if not os.path.exists(CHROMA_DIR):
        st.error(
            "❌ Base vetorial não encontrada. "
            "Execute `python ingest.py` antes de iniciar o app."
        )
        st.stop()

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )

    vectorstore = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=api_key,
        temperature=0.1,   # baixo para respostas mais determinísticas e precisas
    )

    return vectorstore, llm


# ─────────────────────────────────────────────
# Motor de inferência
# ─────────────────────────────────────────────

def buscar_contexto(vectorstore: Chroma, pergunta: str) -> tuple[list, float]:
    """
    Realiza busca semântica no ChromaDB e retorna os chunks mais relevantes
    junto com a menor distância encontrada (usada para detectar off-topic).

    Retorna: (lista de Documents, menor distância)
    """
    inicio = time.time()
    resultados = vectorstore.similarity_search_with_score(pergunta, k=TOP_K)
    latencia = time.time() - inicio

    docs   = [r[0] for r in resultados]
    scores = [r[1] for r in resultados]
    menor_score = min(scores) if scores else 999

    return docs, menor_score, latencia


def montar_contexto(docs: list) -> str:
    """
    Formata os chunks recuperados em um bloco de contexto estruturado
    para injeção no prompt do sistema.
    """
    trechos = []
    for i, doc in enumerate(docs):
        pagina = doc.metadata.get("page", "?")
        trechos.append(f"[Trecho {i+1} — Página {pagina}]\n{doc.page_content}")
    return "\n\n---\n\n".join(trechos)


def gerar_resposta(llm, pergunta: str, contexto: str) -> str:
    """
    Envia o prompt ao Gemini com o contexto recuperado e retorna a resposta.
    """
    system_msg = SystemMessage(content=SYSTEM_PROMPT.format(contexto=contexto))
    human_msg  = HumanMessage(content=pergunta)
    resposta   = llm.invoke([system_msg, human_msg])
    return resposta.content


# ─────────────────────────────────────────────
# Interface Streamlit
# ─────────────────────────────────────────────

def configurar_pagina():
    st.set_page_config(
        page_title="Manual BCC/UFRJ — Assistente RAG",
        page_icon="📚",
        layout="wide",
    )


def renderizar_sidebar(logs: dict | None):
    """
    Painel lateral com informações de transparência:
      - Instruções de uso
      - Logs da última consulta (latência + chunks brutos)
    """
    with st.sidebar:
        st.title("📊 Painel de Logs")
        st.caption("Transparência do sistema RAG")

        st.divider()

        if not logs:
            st.info("Os logs da próxima consulta aparecerão aqui.")
            st.divider()
            st.markdown("**Como usar:**")
            st.markdown(
                "- Faça perguntas sobre o curso BCC da UFRJ\n"
                "- O assistente consulta o Manual do Aluno\n"
                "- Toda resposta vem com a página de origem"
            )
            st.markdown("**Exemplos de perguntas:**")
            st.markdown(
                "- Como trancar uma disciplina?\n"
                "- Qual o coeficiente mínimo para me formar?\n"
                "- O que é o Ciclo Básico?\n"
                "- Como funciona o aproveitamento de estudos?"
            )
            return

        # Logs da última consulta
        st.metric("⏱️ Latência da busca vetorial", f"{logs['latencia']:.3f}s")
        st.metric("📏 Similaridade mínima", f"{logs['score']:.4f}")

        if logs["score"] > SCORE_THRESHOLD:
            st.warning("⚠️ Baixa similaridade — pergunta pode estar fora do escopo do manual.")
        else:
            st.success("✅ Alta similaridade — resposta baseada no manual.")

        st.divider()
        st.markdown("**🔍 Chunks recuperados do ChromaDB:**")

        for i, doc in enumerate(logs["docs"]):
            pagina = doc.metadata.get("page", "?")
            with st.expander(f"Trecho {i+1} — Página {pagina}"):
                st.text(doc.page_content)


def inicializar_historico():
    """Inicializa o histórico de mensagens na sessão do Streamlit."""
    if "mensagens" not in st.session_state:
        st.session_state.mensagens = [
            {
                "role": "assistant",
                "content": (
                    "Olá! Sou o assistente virtual do **Manual do Aluno do BCC/UFRJ**. 👋\n\n"
                    "Posso responder dúvidas sobre o curso, como disciplinas, "
                    "trancamentos, coeficientes, aproveitamento de estudos e muito mais.\n\n"
                    "Como posso ajudar?"
                ),
            }
        ]
    if "logs" not in st.session_state:
        st.session_state.logs = None


def renderizar_historico():
    """Renderiza todas as mensagens do histórico na tela."""
    for msg in st.session_state.mensagens:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Exibe fontes se a mensagem tiver metadados de origem
            if msg.get("fontes"):
                with st.expander("📄 Fontes consultadas"):
                    for fonte in msg["fontes"]:
                        st.caption(fonte)


# ─────────────────────────────────────────────
# Loop principal
# ─────────────────────────────────────────────

def main():
    configurar_pagina()

    # Carrega recursos (cacheado)
    vectorstore, llm = carregar_recursos()

    # Inicializa estado da sessão
    inicializar_historico()

    # Header
    st.title("📚 Assistente do Manual do Aluno — BCC/UFRJ")
    st.caption(
        "Sistema RAG • Base de conhecimento: Manual do Aluno BCC/UFRJ • "
        f"Modelo: {LLM_MODEL} • Embeddings: {EMBEDDING_MODEL}"
    )
    st.divider()

    # Painel lateral com logs
    renderizar_sidebar(st.session_state.logs)

    # Histórico de mensagens
    renderizar_historico()

    # Input do usuário
    pergunta = st.chat_input("Digite sua dúvida sobre o curso BCC da UFRJ...")

    if pergunta:
        # Exibe a mensagem do usuário
        st.session_state.mensagens.append({"role": "user", "content": pergunta})
        with st.chat_message("user"):
            st.markdown(pergunta)

        # Processa e gera resposta
        with st.chat_message("assistant"):
            with st.spinner("Consultando o manual..."):

                # 1. Busca semântica no ChromaDB
                docs, score, latencia = buscar_contexto(vectorstore, pergunta)

                # 2. Verifica se a pergunta está dentro do escopo
                if score > SCORE_THRESHOLD:
                    resposta = (
                        "Desculpe, o Manual do Aluno do BCC não contém "
                        "informações sobre este tópico."
                    )
                    fontes = []
                else:
                    # 3. Monta contexto e gera resposta com o LLM
                    contexto = montar_contexto(docs)
                    resposta = gerar_resposta(llm, pergunta, contexto)

                    # 4. Prepara as fontes para exibição
                    paginas_unicas = sorted(set(
                        d.metadata.get("page", "?") for d in docs
                    ))
                    fontes = [
                        f"Manual do Aluno — BCC/UFRJ, Página {p}"
                        for p in paginas_unicas
                    ]

            # Exibe resposta
            st.markdown(resposta)

            # Exibe fontes consultadas
            if fontes:
                with st.expander("📄 Fontes consultadas"):
                    for fonte in fontes:
                        st.caption(fonte)

        # Atualiza histórico e logs
        st.session_state.mensagens.append({
            "role": "assistant",
            "content": resposta,
            "fontes": fontes,
        })

        st.session_state.logs = {
            "latencia": latencia,
            "score": score,
            "docs": docs,
        }

        # Força atualização do sidebar com os novos logs
        st.rerun()


if __name__ == "__main__":
    main()
