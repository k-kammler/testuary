# Demonstration Data Notice

This directory holds the Toy data of `testuary --demo --demo-language toy`,
the closing run of `langadapter tutorial --for testuary`, recorded on the
file `calc.toy` of LangAdapter's tutorial example. The model answers and the
measured times were recorded in one real run of Testuary 0.2.0 with a real
model (run of 2026-11-12, model deepseek-v4.1-flash:1017 on Ollama Cloud),
the other measurement results in a run of this Testuary release that
replayed those answers with the real tools.

- `project.json` holds `calc.toy` of LangAdapter's tutorial example
  project, unmodified. It is part of LangAdapter, under the Apache
  License 2.0.
- `scenario.json.gz` holds the model answers of the run of Testuary 0.2.0
  and the answers of every operation that started a process in the run of
  this release, with the measured times of the earlier run. The paths of the recording
  machine are stored as placeholders.
- `preset.ini` and `models.ini` hold the run's settings and its key-free
  model alias.

Installed playback needs only the files in this directory and the Toy
adapter of an installed LangAdapter. It runs no model, test, coverage or
mutation tool and contacts no service.
