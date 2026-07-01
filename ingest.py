"""
ingest.py — Fluxo A: Ingestão de Dados
RAG do Manual do Aluno — BCC/UFRJ

Responsabilidades:
  1. Extrair texto do PDF página a página via pdfplumber
  2. Limpar ruídos (números de página soltos, linhas em branco excessivas)
  3. Dividir o texto em chunks com overlap via LangChain
  4. Vetorizar cada chunk com Google Embeddings
  5. Persistir os vetores + metadados no ChromaDB

Execução:
    python ingest.py
    python ingest.py --pdf outro_manual.pdf   # para trocar o PDF de entrada
"""

import os
import re
import argparse
import time
import pdfplumber

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# ─────────────────────────────────────────────
# Configurações centralizadas
# ─────────────────────────────────────────────

# Páginas do sumário (índice) — serão ignoradas na ingestão
# pois contêm texto fragmentado que polui a base vetorial.
# Ajuste este range se o manual mudar de versão.
PAGINAS_SUMARIO = {2, 3}

# Páginas que contêm apenas o número de página (detectadas no diagnóstico)
# São ignoradas automaticamente pela lógica de limpeza, mas listamos
# aqui para documentação.
PAGINAS_SO_NUMERO = {50, 114, 119}

# Parâmetros de chunking
CHUNK_SIZE = 800        # caracteres por chunk
CHUNK_OVERLAP = 150     # overlap entre chunks consecutivos

# Modelo de embeddings do Google
EMBEDDING_MODEL = "models/gemini-embedding-001"

# Nome da coleção no ChromaDB e diretório de persistência
CHROMA_COLLECTION = "manual_bcc_ufrj"
CHROMA_DIR = "./chroma_db"


# ─────────────────────────────────────────────
# 1. Extração e limpeza do PDF
# ─────────────────────────────────────────────

def limpar_texto(texto: str) -> str:
    """
    Remove ruídos comuns em manuais universitários gerados pelo Google Docs:
      - Linhas que são apenas números de página
      - Linhas em branco consecutivas (reduz a 1 linha em branco)
      - Espaços em branco no início/fim de cada linha
    """
    linhas = texto.split("\n")
    linhas_limpas = []

    for linha in linhas:
        linha = linha.strip()

        # Ignora linhas que são exclusivamente um número (número de página)
        if re.fullmatch(r"\d+", linha):
            continue

        linhas_limpas.append(linha)

    # Colapsa múltiplas linhas em branco consecutivas em uma única
    texto_limpo = re.sub(r"\n{3,}", "\n\n", "\n".join(linhas_limpas))

    return texto_limpo.strip()


def extrair_paginas(pdf_path: str) -> list[dict]:
    """
    Abre o PDF e extrai o texto de cada página como um dicionário:
      { "pagina": int, "texto": str }

    Páginas ignoradas:
      - Páginas do sumário (PAGINAS_SUMARIO)
      - Páginas cujo texto limpo ficou vazio ou com menos de 30 chars
        (evita ingerir páginas de separação sem conteúdo útil)
    """
    paginas = []

    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        print(f"[INFO] PDF carregado: {total} páginas encontradas.")

        for i, page in enumerate(pdf.pages):
            num_pagina = i + 1  # pdfplumber é 0-indexed

            # Pula páginas do sumário
            if num_pagina in PAGINAS_SUMARIO:
                print(f"  [SKIP] Página {num_pagina} — sumário ignorado.")
                continue

            texto_bruto = page.extract_text() or ""
            texto = limpar_texto(texto_bruto)

            # Pula páginas sem conteúdo relevante após a limpeza
            if len(texto) < 30:
                print(f"  [SKIP] Página {num_pagina} — conteúdo insuficiente após limpeza.")
                continue

            paginas.append({"pagina": num_pagina, "texto": texto})

    print(f"[INFO] {len(paginas)} páginas válidas extraídas para ingestão.\n")
    return paginas


# ─────────────────────────────────────────────
# 2. Criação de Documents LangChain com metadados
# ─────────────────────────────────────────────

def paginas_para_documents(paginas: list[dict]) -> list[Document]:
    """
    Converte cada página extraída em um Document do LangChain,
    preservando o número de página como metadado.

    O metadado 'source' será exibido pela interface (Streamlit)
    como rastreabilidade da resposta — ex: "Manual do Aluno, Página 14".
    """
    documents = []
    for p in paginas:
        doc = Document(
            page_content=p["texto"],
            metadata={
                "source": "Manual do Aluno — BCC/UFRJ",
                "page": p["pagina"],
            },
        )
        documents.append(doc)
    return documents


# ─────────────────────────────────────────────
# 3. Chunking
# ─────────────────────────────────────────────

def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Divide os Documents em chunks menores usando RecursiveCharacterTextSplitter.

    O splitter tenta quebrar o texto em separadores naturais (parágrafos,
    frases, palavras) antes de cortar no limite de caracteres, preservando
    ao máximo a coerência semântica de cada chunk.

    O metadado 'page' é propagado automaticamente pelo LangChain para
    todos os chunks derivados de uma mesma página.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    print(f"[INFO] Chunking concluído: {len(documents)} páginas → {len(chunks)} chunks.")
    print(f"       Parâmetros: chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}\n")

    return chunks


# ─────────────────────────────────────────────
# 4. Vetorização e persistência no ChromaDB
# ─────────────────────────────────────────────

def ingerir_no_chroma(chunks: list[Document], api_key: str) -> None:
    import time

    print(f"[INFO] Inicializando modelo de embeddings: {EMBEDDING_MODEL}")
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )

    print(f"[INFO] Criando base vetorial em '{CHROMA_DIR}' (coleção: '{CHROMA_COLLECTION}')...")
    print(f"       Processando em lotes para respeitar o rate limit. Aguarde...\n")

    inicio = time.time()
    BATCH_SIZE = 20  # chunks por lote
    ESPERA_ENTRE_LOTES = 60  # segundos entre lotes (seguro para 100 req/min)

    # Inicializa o vectorstore vazio
    vectorstore = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    # Processa em lotes com pausa entre eles
    total_lotes = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(chunks), BATCH_SIZE):
        lote = chunks[i:i + BATCH_SIZE]
        lote_num = (i // BATCH_SIZE) + 1
        print(f"  [LOTE {lote_num}/{total_lotes}] Vetorizando {len(lote)} chunks...")
        vectorstore.add_documents(lote)
        if i + BATCH_SIZE < len(chunks):
            print(f"  [AGUARDANDO] {ESPERA_ENTRE_LOTES}s para respeitar rate limit...")
            time.sleep(ESPERA_ENTRE_LOTES)

    duracao = time.time() - inicio
    print(f"\n[OK] Ingestão concluída em {duracao:.1f}s.")
    print(f"     {len(chunks)} chunks vetorizados e salvos em '{CHROMA_DIR}'.")
    print(f"\n[DICA] Para reingerir do zero, apague a pasta '{CHROMA_DIR}' antes de rodar novamente.\n")

    print("[TESTE] Executando busca de sanidade para validar a base vetorial...")
    resultado = vectorstore.similarity_search("como trancar uma disciplina", k=2)
    print(f"  Query: 'como trancar uma disciplina'")
    for i, doc in enumerate(resultado):
        print(f"  Resultado {i+1} — Página {doc.metadata.get('page', '?')}:")
        print(f"    {doc.page_content[:120]}...")
    print("\n[OK] Base vetorial pronta para uso pelo app.py\n")


# ─────────────────────────────────────────────
# Ponto de entrada
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ingestão do Manual do Aluno BCC/UFRJ no ChromaDB.")
    parser.add_argument(
        "--pdf",
        default="manual_do_aluno.pdf",
        help="Caminho para o PDF do Manual do Aluno (padrão: manual_do_aluno.pdf)",
    )
    args = parser.parse_args()

    # Carrega variáveis de ambiente do arquivo .env
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "[ERRO] Variável GOOGLE_API_KEY não encontrada.\n"
            "       Crie um arquivo .env na raiz do projeto com:\n"
            "       GOOGLE_API_KEY=sua_chave_aqui"
        )

    if not os.path.exists(args.pdf):
        raise FileNotFoundError(
            f"[ERRO] PDF não encontrado: '{args.pdf}'\n"
            f"       Coloque o arquivo na raiz do projeto ou use --pdf <caminho>"
        )

    print("=" * 55)
    print("  RAG BCC/UFRJ — Fluxo A: Ingestão de Dados")
    print("=" * 55)
    print(f"  PDF: {args.pdf}")
    print(f"  Embeddings: {EMBEDDING_MODEL}")
    print(f"  ChromaDB: {CHROMA_DIR} / coleção '{CHROMA_COLLECTION}'")
    print(f"  Chunk size: {CHUNK_SIZE} chars | Overlap: {CHUNK_OVERLAP} chars")
    print("=" * 55 + "\n")

    # Pipeline completo
    paginas   = extrair_paginas(args.pdf)
    documents = paginas_para_documents(paginas)
    chunks    = chunk_documents(documents)
    ingerir_no_chroma(chunks, api_key)


if __name__ == "__main__":
    main()
