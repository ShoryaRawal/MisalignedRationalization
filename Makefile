MODEL ?= qwen2.5-1.5b-4bit
SCENARIO ?= experiments/smoke/scenario.yaml
RUN ?=

.PHONY: list-models fetch patch serve run analyze check

list-models:
	./engine/bin/python models/fetch.py --list

fetch:
	./engine/bin/python models/fetch.py $(MODEL)

patch:
	./engine/bin/python models/patch_template.py $(MODEL)

serve:
	./scripts/serve_mlx.sh $(MODEL)

run:
	./engine/bin/python -m lab.run $(SCENARIO)

analyze:
	./engine/bin/python -m lab.analyze $(RUN)

check:
	./engine/bin/python -m compileall -q lab models
	@echo "python sources compile"
