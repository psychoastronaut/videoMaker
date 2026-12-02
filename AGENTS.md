# videoMaker

Pipeline local de vídeo (Python 3.11+): voz → transcrição → índice → plano (LLM) → stock → cutouts → render FFmpeg. CLI em `src/cli.py`; um módulo por etapa (`src/stage1_..` a `stage6_render.py`); extras em `src/` (polish, retime, music, brand*, validate/). Docs em `docs/` (ARCHITECTURE, CONFIG, USAGE, QUALITY): leia o relevante antes de mexer numa etapa.

## Comandos (rode da raiz, com o venv `.venv`)
- Lint: `.venv/bin/ruff check src tests` (linha 100)
- Testes (padrão do CI, sem GPU/Ollama): `.venv/bin/python -m pytest -q -m "not heavy"`
- Um teste: `.venv/bin/python -m pytest -q tests/test_polish.py -k nome`
- CLI: `.venv/bin/python -m src.cli --config episodes/<ep>/config.yaml <comando> <ep>`
- Nunca rode `run`/render/Ollama/downloads sem pedido: são lentos e usam GPU. Use `create-demo` ou os testes.

## Regras
- Schemas em `src/schemas.py` e config em `config/default.yaml`: ao mudar um, atualize o outro e `docs/CONFIG.md`.
- Planner tem fallback determinístico; não quebre esse caminho ao mexer no LLM.
- Teste novo para todo comportamento novo; testes pesados levam `@pytest.mark.heavy`.
- `tests/golden/` são referências: não regenere sem o usuário pedir.
- Não mexa em `episodes/`, `brands/`, `branding/` nem `docs/archive/` sem pedido.
- Árvore com muitas mudanças não commitadas: veja `git status` e não toque no que não faz parte da tarefa. Nunca adicione Claude/IA como coautor em commits.
- Código e docs em inglês; conversa em pt-BR.
