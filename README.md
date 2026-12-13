# eyai — Czat AI

Prosty czat AI oparty na **LangChain** z pamięcią rozmowy, narzędziami wyszukiwania oraz dwoma interfejsami: terminalowym (CLI) i wbudowanym czatem webowym.

## Możliwości

- **Pamięć rozmowy** (`chat_history`) pomiędzy kolejnymi wiadomościami.
- **Narzędzia agenta**:
  - `web_search` — wyszukiwanie w internecie przez DuckDuckGo.
  - `wikipedia_lookup` — pobieranie informacji z Wikipedii.
  - `get_current_datetime` — aktualna data i godzina.
  - `calculate` — bezpieczny kalkulator matematyczny (AST).
  - `save_note` — zapisywanie notatek i podsumowań w folderze `notes/`.
- **Dostawcy modeli**: OpenAI (oraz API zgodne z OpenAI przez `OPENAI_BASE_URL`, np. Ollama/OpenRouter), Anthropic Claude oraz lokalny tryb `--demo` bez klucza API.
- **Tryb ustrukturyzowanego JSON** (`--structured` lub `/structured`) — odpowiedź zgodna ze schematem `StructuredResponse` (`topic`, `summary`, `sources`, `tools_used`).
- **Czat terminalowy i przeglądarkowy** (`--web`).

## Konfiguracja

1. Skopiuj `.env.example` do `.env`:

   ```bash
   cp .env.example .env
   ```

2. Wpisz swój `OPENAI_API_KEY` lub `ANTHROPIC_API_KEY` w pliku `.env`.

## Uruchomienie

- **Interaktywny czat w terminalu**:
  ```bash
  ./bin/python main.py
  ```

- **Czat webowy w przeglądarce**:
  ```bash
  ./bin/python main.py --web
  ```

- **Testowanie bez klucza API (tryb demo)**:
  ```bash
  ./bin/python main.py --demo
  ./bin/python main.py --web --demo
  ```

- **Pojedyncze zapytanie z linii poleceń**:
  ```bash
  ./bin/python main.py -m "Napisz haiku o programiście"
  ```

## Komendy w czacie terminalowym

- `/help` — lista komend
- `/tools` — lista narzędzi agenta
- `/history` — historia rozmowy
- `/clear` — wyczyszczenie historii
- `/structured` — przełączenie trybu JSON
- `/model <nazwa>` — zmiana modelu
- `/save [nazwa_pliku]` — zapis rozmowy w `notes/`
- `exit` / `quit` — wyjście

## Testy

```bash
./bin/python -m unittest discover -s tests -v
```
