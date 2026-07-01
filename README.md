# 📚 RAG — Manual do Aluno BCC/UFRJ

Assistente virtual baseado em **Retrieval-Augmented Generation (RAG)** para consulta ao Manual do Aluno do Bacharelado em Ciência da Computação da UFRJ.

O sistema responde perguntas sobre o curso citando a página exata do manual, sem alucinar informações externas.

---

## 🛠️ Stack Tecnológica

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.10+ |
| Framework RAG | LangChain |
| Banco Vetorial | ChromaDB (local) |
| Embeddings | Google `text-embedding-004` |
| LLM | Google Gemini 1.5 Flash |
| Interface | Streamlit |
| Extração de PDF | pdfplumber |

---

## 📁 Estrutura do Projeto

```
rag_bcc/
├── .env                  # Chave de API (nunca commitar — ver .gitignore)
├── .env.example          # Template do .env para novos membros da equipe
├── .gitignore            # Protege .env, chroma_db/ e .venv/
├── requirements.txt      # Dependências fixas do projeto
├── README.md             # Este arquivo
│
├── manual_do_aluno.pdf   # PDF fonte (não commitar se for grande)
│
├── ingest.py             # Fluxo A: extração, chunking e ingestão no ChromaDB
├── app.py                # Fluxo B: interface Streamlit + motor de inferência
│
└── chroma_db/            # Base vetorial gerada pelo ingest.py (não commitar)
```

---

## ⚙️ Setup do Ambiente (passo a passo)

### 1. Pré-requisitos

- Python 3.10 ou superior instalado
- VS Code com a extensão **Python** (Microsoft)
- Conta Google com acesso ao [Google AI Studio](https://aistudio.google.com/app/apikey)

### 2. Clonar o repositório

```bash
git clone <url-do-repositorio>
cd rag_bcc
```

### 3. Criar e ativar o ambiente virtual

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

> Após ativar, o terminal exibirá `(.venv)` no início da linha. Sempre ative o venv antes de rodar qualquer script do projeto.

### 4. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 5. Configurar a chave de API

```bash
# Copie o template
cp .env.example .env
```

Abra o arquivo `.env` e substitua o placeholder pela sua chave real:

```
GOOGLE_API_KEY=cole_sua_chave_aqui
```

> Para obter a chave: acesse [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) → "Create API Key".

### 6. Adicionar o PDF do Manual do Aluno

Coloque o arquivo PDF na raiz do projeto com o nome:

```
manual_do_aluno.pdf
```

---

## 🚀 Execução

### Passo 1 — Ingestão (rodar apenas uma vez)

Processa o PDF, gera os chunks e popula o banco vetorial ChromaDB:

```bash
python ingest.py
```

Ao final, o script exibe um teste de sanidade automático confirmando que a base está pronta.

> ⚠️ Se precisar reingerir (ex: PDF atualizado), apague a pasta `chroma_db/` antes de rodar novamente.

### Passo 2 — Iniciar o app

```bash
streamlit run app.py
```

O navegador abrirá automaticamente em `http://localhost:8501`.

---

## 💡 Como funciona

```
Usuário digita pergunta
        ↓
Pergunta é vetorizada (Google Embeddings)
        ↓
ChromaDB retorna os 3 chunks mais similares
        ↓
Chunks + pergunta são injetados em prompt restritivo
        ↓
Gemini 1.5 Flash gera a resposta
        ↓
Interface exibe resposta + página de origem
```

---

## 🔒 Segurança

- A `GOOGLE_API_KEY` **nunca** deve ser colocada diretamente no código
- O arquivo `.env` está listado no `.gitignore` e não será commitado
- Cada membro da equipe mantém seu próprio `.env` local

---

## 👥 Equipe

Projeto acadêmico — Bacharelado em Ciência da Computação, UFRJ.
