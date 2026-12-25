## Tests

### Installation

```bash
pip install pytest pytest-asyncio
```

### Usage:

The regular CI suite uses `python -m pytest test -m 'not translation_integration'`.
Run the CI workflow manually to also test external providers and model downloads,
or use `python -m pytest test -m translation_integration` locally. The provider sweep excludes Papago.

Run all tests
```bash
pytest test/
```

Run specific translator test
```bash
pytest test/test_translation_manual.py --translator sugoi --target-lang ENG
```

To disable stdout capture add `-s --log-cli-level=DEBUG`
