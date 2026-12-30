# Ingestão e Busca Semântica com LangChain e Postgres

Aplicação de linha de comando que lê um PDF, armazena seu conteúdo no PostgreSQL com pgVector e responde perguntas somente com base nele.

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

## Pré-requisitos

- Python 3.12 (algumas dependências fixadas não têm pacote pronto para o 3.14)
- Docker com Docker Compose
- Uma [API Key da OpenAI](https://platform.openai.com/api-keys) com crédito

## Configuração

Execute todos os comandos na raiz do projeto.

1. Crie o ambiente virtual e instale as dependências:

   ```bash
   python3.12 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

   Sem o Python 3.12 instalado, use o [uv](https://docs.astral.sh/uv/) no lugar do primeiro comando: `uv venv --seed --python 3.12 venv`.

2. Crie o arquivo de configuração e preencha `OPENAI_API_KEY`:

   ```bash
   cp .env.example .env
   ```

| Variável | Uso |
| --- | --- |
| `OPENAI_API_KEY` | Chave da OpenAI |
| `OPENAI_EMBEDDING_MODEL` | Modelo que gera os vetores |
| `OPENAI_CHAT_MODEL` | Modelo que responde às perguntas |
| `POSTGRES_PORT` | Porta do banco na sua máquina |
| `DATABASE_URL` | Conexão com o banco |
| `PG_VECTOR_COLLECTION_NAME` | Nome da collection de vetores |
| `PDF_PATH` | Caminho do PDF |

Se a porta 5432 já estiver em uso, altere-a em `POSTGRES_PORT` **e** em `DATABASE_URL`.

Se um modelo tiver sido descontinuado, escolha outro na [lista oficial](https://developers.openai.com/api/docs/models).

## Execução

1. Suba o banco e confirme que `postgres_rag` está `healthy` e que `bootstrap_vector_ext`, que cria a extensão pgVector, terminou com `Exited (0)`:

   ```bash
   docker compose up -d
   docker compose ps -a
   ```

2. Faça a ingestão do PDF:

   ```bash
   python src/ingest.py
   ```

   Resultado esperado: `Ingestão concluída: 67 chunks armazenados.`

   Na primeira execução, a biblioteca também mostra o aviso `Collection not found`, que pode ser ignorado.

3. Inicie o chat. Para encerrar, digite `sair` ou use Ctrl+C:

   ```bash
   python src/chat.py
   ```

### Refazer a ingestão

Cada ingestão substitui a anterior, sem duplicar dados. Não use o chat enquanto ela estiver rodando. Se ela falhar, corrija a causa e execute-a de novo.

Ao trocar `OPENAI_EMBEDDING_MODEL`, refaça a ingestão: vetores de modelos diferentes não são compatíveis.

## Como funciona

- `src/ingest.py`: divide o PDF em chunks de 1000 caracteres com overlap de 150, gera os embeddings e os grava no banco.
- `src/search.py`: busca os 10 chunks mais relevantes para a pergunta, monta o prompt e chama a LLM.
- `src/chat.py`: recebe as perguntas e mostra as respostas no terminal.
- `src/config.py`: lê e valida as variáveis de ambiente.

## Testes

Os testes não chamam a OpenAI, mas precisam do banco ativo e do arquivo `.env`:

```bash
python -m unittest discover -s tests
```

## Encerrar

```bash
docker compose down
```

Para apagar também os dados armazenados, use `docker compose down -v`.
