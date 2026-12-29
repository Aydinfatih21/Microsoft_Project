# Ask questions about Turkish documents, offline

[![tests](https://github.com/Aydinfatih21/microsoft_project/actions/workflows/tests.yml/badge.svg)](https://github.com/Aydinfatih21/microsoft_project/actions/workflows/tests.yml)

Load a PDF or a text file, ask in Turkish and get an answer together with the passages it is based on. The embedding model and
the chat model run on your own computer, which matters for documents that may not be uploaded anywhere, such as patient
lists. The app works with [Foundry Local](https://learn.microsoft.com/azure/foundry-local/), [Ollama](https://ollama.com) and
other servers with an OpenAI-compatible API. The user interface is Turkish.

![The app answers three questions about the example documents](docs/screenshot.png)

The first version was one script that often answered wrongly. This version finds out why, fixes the causes and keeps the old code
as a baseline.

## Results

<!-- results -->

## What went wrong, and what changed

| First version | Why | Now |
|---|---|---|
| Words were cut in half, and a PDF without any table turned into 51 "records" | Columns were guessed from the positions of letters, on every page | A column border must be a gap that stays empty in every line. Running text has no such gaps |
| "How many patients?" returned the number of stored text pieces | A model that sees three passages cannot count a table | Code counts the rows. If it cannot do that reliably, the app says so instead of guessing |
| A question about one patient sent up to 24 others to the model | Whole tables were stored as one piece | One table row is one record |
| Names without Turkish letters or with a suffix were missed, and so were dates such as *30 Kasım* | Only identical words counted | Letters are folded, words are cut to five letters and all dates get one format. BM25 and embeddings are combined |
| 60 table rows, 8,000 characters, grew to 236,000 | `sentences[-0:]` is the whole list, not an empty one | Fixed, with a regression test |
| An interrupted upload left half a document behind | Every piece was saved on its own | One transaction per document |
| Anyone on the same network could open the app | Default setting of Streamlit | It listens on `127.0.0.1` and sends no usage statistics |

Cutting Turkish words after five letters sounds crude, but works about as well for search as a full lemmatiser
([Can et al., 2008](https://doi.org/10.1002/asi.20750)).

## How it works

```mermaid
flowchart LR
    file[PDF or TXT] --> parse[Table rows and text passages]
    parse --> embed[Embedding model] --> db[(SQLite)]
    q[Question] --> count{"How many?"}
    count -->|yes| code[Count rows in code] --> answer[Answer]
    count -->|no| search["Search: words (BM25) + embeddings"]
    db --> search --> chat[Chat model] --> answer
    db --> code
```

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app needs a model server. With Foundry Local on Windows:

```powershell
winget install Microsoft.FoundryLocal
foundry model load qwen3-embedding-0.6b
foundry model load qwen2.5-1.5b
foundry server status        # prints the address
```

With Ollama on any system:

```bash
ollama pull qwen3-embedding:0.6b && ollama pull qwen2.5:1.5b
export LLM_BASE_URL=http://127.0.0.1:11434/v1 EMBED_MODEL=qwen3-embedding:0.6b CHAT_MODEL=qwen2.5:1.5b
```

Address and models can also be changed in the sidebar. The button *Uydurma örnek dosyaları ekle* loads the example documents.

## Limits

- The benchmark documents are synthetic and small: one table with 48 rows and two texts. They show whether the known faults are
  gone, not how the app does on your documents.
- One table per page is read as a table. Scanned pages contain no text and need OCR first.
- Counting understands exact values from the table and plain negation. Ranges such as "after 30 November" are refused.
- Only three passages reach the model, so questions like "list everyone who..." get incomplete answers.
- The app has no user accounts. Do not open it to a network with real patient data.

## Files

```
app.py               user interface (Streamlit)
localrag/            parsing, search, counting, storage, model access
benchmark/           first version, questions, runner and stored results
examples/            synthetic documents and their generator
tests/               78 tests with a stand-in for the models
```

`python -m benchmark.run` repeats the measurements that need no model. The full benchmark runs on GitHub: push a branch whose
name starts with `bench/`.

## Author

Fatih Aydın, Electrical and Electronics Engineering, Dicle University.

This version was developed with Claude (Anthropic) as an AI assistant, which wrote most of the code and text. Code: MIT license.
All people and institutions in the example files are invented.
