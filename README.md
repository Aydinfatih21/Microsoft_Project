# Ask questions about Turkish documents, offline

[![tests](https://github.com/Aydinfatih21/turkish-document-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/Aydinfatih21/turkish-document-qa/actions/workflows/tests.yml) [Türkçe](README.tr.md)

Load a PDF or a text file, ask in Turkish and get an answer together with the passages it is based on. The embedding model and
the chat model run on your own computer, which matters for documents that may not be uploaded anywhere, such as patient
lists. The app works with [Foundry Local](https://learn.microsoft.com/azure/foundry-local/), [Ollama](https://ollama.com) and
other servers with an OpenAI-compatible API. The user interface is Turkish.

![The app answers three questions about the example documents](docs/screenshot.png)

The first version was one script that often answered wrongly. This version finds out why, fixes the causes and keeps the old code
as a baseline.

## Results

78 questions about three synthetic documents: an appointment list with 48 people, the rules of a clinic and the manual of a
device. *Declined* means that the app said it found nothing. Only a wrong answer can mislead the reader.

| Version | Chat model | Right | Declined | Wrong |
|---|---|---|---|---|
| First version | `qwen2.5:1.5b` | 35 | 14 | 29 |
| Now | `qwen2.5:1.5b` | 39 | 31 | 8 |
| Now | `gemma3:1b` | 43 | 25 | 10 |
| Now | `qwen2.5:3b` | 61 | 16 | 1 |
| Now | `gemma3:4b` | 72 | 3 | 3 |

Right answers by kind of question:

| | Questions | First version, `qwen2.5:1.5b` | Now, `qwen2.5:1.5b` | Now, `gemma3:4b` |
|---|---|---|---|---|
| Person, full name | 12 | 7 | 9 | 12 |
| Person, typed quickly | 10 | 5 | 6 | 10 |
| Date to person | 12 | 1 | 0 | 12 |
| Rules and manual | 26 | 17 | 8 | 23 |
| How many | 8 | 0 | 7 | 7 |
| Not in the documents | 10 | 5 | 9 | 8 |

The new version makes far fewer mistakes even with the old model, but that model stays weak: it now declines when it is unsure
and answers fewer questions about the rules than before. `gemma3:4b` is the better choice if the computer can run it. Its three
wrong answers are one rule and two questions about doctors, who do not appear in the documents.

Search alone, measured by whether the answer is among the passages that the model gets to see:

| Search | Answer found | Other people in the passages, on average |
|---|---|---|
| First version | 55 of 60 | 20.0 |
| Now, words only | 58 of 60 | 0.1 |
| Now, embeddings only | 40 of 60 | 1.1 |
| Now, both | 60 of 60 | 0.2 |

**How the prompt was chosen.** Good search was not enough: small models often declined although the right row was in front of
them. Three prompts and three ways to show the passages were compared on other documents (a library list, dorm rules and a
bicycle manual), so that the numbers above stay honest. Each cell shows right / wrong answers of four chat models together,
out of 216:

| Prompt | All rows found | Only matching rows | Only matching rows, as lists |
|---|---|---|---|
| original | 95 / 31 | 102 / 27 | 120 / 32 |
| short, code word | 111 / 40 | 125 / 30 | 129 / 28 |
| short, sentence | 127 / 73 | 146 / 49 | 145 / 52 |

"Code word" and "sentence" are two ways to let the model say that it found nothing. Leaving out rows about other people helped with
every prompt. The app uses the variant with the most right minus wrong answers: the short prompt with a code word and only
matching rows, shown as lists.

**Date ranges and complete lists.** "Who has an appointment after 1 December?" needs the whole table, not three passages. Code
answers such questions, without a language model. While it was written, only 18 questions about the clinic table were used. Another
18 questions about a library table had been written before and were asked for the first time at the end:

| | Right | Declined | Wrong |
|---|---|---|---|
| Clinic, used while writing the code | 18 | 0 | 0 |
| Library, first time asked | 15 | 3 | 0 |
| Library, after fixing the three gaps | 18 | 0 | 0 |

Right means the exact number, or every name on the list and no other. Seven of the 36 questions are unclear on purpose, for
example because the table has two date columns. There, declining is the right answer. The version before this one declined every
range and could name at most three people ([questions](benchmark/filters.py), [results](benchmark/results_filters.json)).

Everything is stored in [benchmark/](benchmark): the [questions](benchmark/questions.py), every reply
([final run](benchmark/results_models.json), [comparison of prompts](benchmark/results_tuning.json)) and the code. Replies are
judged by fixed patterns, not by another language model.

## What went wrong, and what changed

| First version | Why | Now |
|---|---|---|
| Words were cut in half, and a PDF without any table turned into 51 "records" | Columns were guessed from the positions of letters, on every page | A column border must be a gap that stays empty in every line. Running text has no such gaps |
| "How many patients?" returned the number of stored text pieces | A model that sees three passages cannot count a table | Code counts the rows. If it cannot do that reliably, the app says so instead of guessing |
| A question about one patient also sent the data of 20 others to the model, on average | Whole tables were stored as one piece | One table row is one record, and rows about other people are dropped |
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
    q[Question] --> count{"How many? List all?"}
    count -->|yes| code[Filter rows in code] --> answer[Answer]
    count -->|no| search["Search: words (BM25) + embeddings"]
    db --> search --> chat[Chat model] --> answer
    db --> code
```

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app needs a model server. The numbers above were measured with Ollama:

```bash
ollama pull qwen3-embedding:0.6b && ollama pull gemma3:4b
export LLM_BASE_URL=http://127.0.0.1:11434/v1 EMBED_MODEL=qwen3-embedding:0.6b CHAT_MODEL=gemma3:4b
```

The defaults in [config.py](localrag/config.py) are for Foundry Local on Windows, for which the first version was written:

```powershell
winget install Microsoft.FoundryLocal
foundry model load qwen3-embedding-0.6b
foundry model load qwen2.5-1.5b
foundry server status        # prints the address
```

Address and models can also be changed in the sidebar. The button *Uydurma örnek dosyaları ekle* loads the example documents.

## Limits

- The benchmark documents are synthetic and small. They show whether the known faults are gone, not how the app does on your
  documents.
- One table per page is read as a table. Scanned pages contain no text and need OCR first.
- Counts and lists understand exact values from the table, dates and months. "Tomorrow", "the next one" or "older than 40" are
  declined.
- Everything else is answered from three passages, so a question that needs more of a long text gets an incomplete answer.
- The app has no user accounts. Do not open it to a network with real patient data.

## Files

```
app.py               user interface (Streamlit)
localrag/            parsing, search, counting, storage, model access
benchmark/           first version, questions, comparison of prompts, stored results
examples/            synthetic documents and their generator
tests/               101 tests with a stand-in for the models
```

`python -m benchmark.run` repeats the measurements that need no model. The others run on GitHub: push a branch whose name starts
with `bench/` for the benchmark or `tuning/` for the comparison of prompts.

## Author

Fatih Aydın, Electrical and Electronics Engineering, Dicle University.

Code: MIT license.
All people and institutions in the example files are invented.
