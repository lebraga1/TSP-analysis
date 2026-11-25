# TSP – Análise Empírica

Implementação e avaliação de algoritmos para o Problema do Caixeiro Viajante (TSP).

## Alunos

* Leônidas José Furtado Braga - 2023079815
* Yuri Viana - 2024101466

## LLMs

O código foi inicialmente gerado utilizando LLMs e então refatorado para corrigir problemas e incompatibilidades.

[Histórico para geração da parte experimental](https://chatgpt.com/share/6b063fc7-cc70-83ea-b6dd-c755778dd721)

[Histórico para analise experimental](https://pastebin.com/rJ7MreeJ)

## Requisitos

- Python 3.10 ou superior.
- Dependências listadas em `requirements.txt`.

## Instalação

Crie e ative um ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

## Execução

Para executar os experimentos com as configurações padrão:

```bash
python benchmark.py
```

Os resultados são salvos em:

```text
results/benchmark.json
```

## Parâmetros opcionais

É possível personalizar a execução:

```bash
python benchmark.py --time-limit 1800 --repetitions 5 --bnb-repetitions 3
```

- `--time-limit`: limite de tempo, em segundos, para cada execução do Branch-and-Bound.
- `--repetitions`: número de repetições das heurísticas.
- `--bnb-repetitions`: número de repetições do Branch-and-Bound.
- `--data-dir`: diretório das instâncias.
- `--output`: caminho do arquivo JSON de saída.
- `--no-memory`: desativa a medição de memória.
