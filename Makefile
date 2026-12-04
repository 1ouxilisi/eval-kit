.PHONY: run test docker clean

run:            ## run the harness locally, rule baseline
	python3 -m runner.main --data data/eval_set.jsonl --out out

test:           ## self-check: metrics must satisfy known invariants
	python3 -m runner.selftest

docker:         ## the command a reviewer actually runs
	docker compose up --build

clean:
	rm -rf out/*.json out/*.md out/*.jsonl __pycache__ runner/__pycache__
