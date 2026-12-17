SHELL := /bin/sh

COMPOSE ?= docker compose
COMPOSE_FILE ?= docker-compose.yaml
COMPOSE_CMD = $(COMPOSE) -f $(COMPOSE_FILE)

TRAIN_CONFIG ?= ./configs/rcm_change_detection_changeformer_all9bands.yaml
TRAIN_CMD ?= fit
BENCHMARK_ARGS ?=
VALIDATE_ARGS ?= --cli --load-weights
CHECK_ARGS ?=

.PHONY: build train benchmark-start benchmark-dry-run benchmark-validate \
	benchmark-check benchmark-stop logs-benchmark down

build:
	$(COMPOSE_CMD) build geo-deep-learning model_benchmark_orchestrator

train:
	TRAIN_CONFIG="$(TRAIN_CONFIG)" CLI_COMMAND="$(TRAIN_CMD)" \
		$(COMPOSE_CMD) run --rm geo-deep-learning

benchmark-start:
	BENCHMARK_ARGS="$(BENCHMARK_ARGS)" \
		$(COMPOSE_CMD) --profile benchmark up -d --build --force-recreate model_benchmark_orchestrator

benchmark-dry-run:
	BENCHMARK_ARGS="$(BENCHMARK_ARGS)" \
		$(COMPOSE_CMD) --profile benchmark run --rm --build model_benchmark_orchestrator --dry-run

benchmark-validate:
	$(COMPOSE_CMD) --profile benchmark run --rm --build --entrypoint python \
		model_benchmark_orchestrator /app/scripts/validate_benchmark_configs.py $(VALIDATE_ARGS)

benchmark-check:
	$(COMPOSE_CMD) --profile benchmark run --rm --build --entrypoint python \
		model_benchmark_orchestrator /app/scripts/check_benchmark_outputs.py $(CHECK_ARGS)

logs-benchmark:
	$(COMPOSE_CMD) --profile benchmark logs -f --tail=200 model_benchmark_orchestrator

benchmark-stop:
	$(COMPOSE_CMD) --profile benchmark rm --stop --force model_benchmark_orchestrator

down:
	$(COMPOSE_CMD) down
