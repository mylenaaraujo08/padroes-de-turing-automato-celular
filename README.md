# Padrões de Turing em autômatos celulares de reação-difusão

**Autora:** Ingrid Mylena de Oliveira Araujo
**Disciplina:** Autômatos Celulares (projeto final)

## Do que se trata

Duas substâncias químicas, U e V, ficam numa grade de células. V se multiplica comendo U.
As duas se espalham para as células vizinhas, mas U se espalha mais rápido.
Com regras tão simples, a grade desenha sozinha **pontos, listras, labirintos e buracos**,
parecidos com as manchas de alguns animais. Esse é o modelo de **Gray–Scott**.

Aqui ele é um **autômato celular**: cada célula só olha para as vizinhas, e todas mudam ao mesmo tempo.

Duas taxas controlam o desenho: **F** (quanto U é reposto) e **k** (quanto V some).
O projeto responde: *qual desenho aparece para cada par (F, k), e esse resultado é confiável?*

![Desenhos para cada valor de F e k](figures/fig1_mosaico.png)

## Principais resultados

- Foram feitas **1.865 simulações** de 20.000 passos cada.
- Em 90,3% das combinações (F, k), as 5 repetições deram o mesmo tipo de desenho.
- O tamanho das manchas é de cerca de **12 células** em quase todo o mapa, seja ponto, labirinto ou buraco.
- Perto da fronteira entre dois desenhos, os mesmos F e k deram labirinto em 18 de 30 repetições e buracos em 12.
- A teoria de Turing prevê padrões só numa faixa bem estreita de F e k. Nenhuma combinação do mapa está nela.
  Os padrões do mapa nascem de um começo com perturbações grandes.

## O que tem em cada pasta

```
src/
  rd.py                    o simulador (a grade e as regras)
  rd_kernel.c              a mesma conta em C, para ficar rápida (opcional)
  metrics.py               descobre o tipo de desenho e mede o tamanho das manchas
  theory.py                a conta da teoria de Turing
  experiments.py           roda os experimentos (coarse, reference, sensitivity, linear)
  analysis.py              calcula as estatísticas e as tabelas
  threshold_sensitivity.py testa se mudar os limites de classificação muda o resultado
  make_figures.py          gera as figuras
tests/test_rd.py           testes automáticos do simulador
experiments/results/       tabelas com os resultados (CSV)
figures/                   figuras com os resultados
ai_prompts_log.md          registro do uso de IA
```

## Como usar

Precisa de Python 3.10 ou mais novo. O `gcc` é opcional: com ele o programa fica bem mais rápido,
e sem ele usa o NumPy automaticamente.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Para refazer os experimentos (os resultados prontos já estão em `experiments/results/`):

```bash
python src/experiments.py coarse         # mapa de F e k (980 simulações)
python src/experiments.py reference      # 7 pontos, 30 repetições cada
python src/experiments.py sensitivity    # 9 variações do programa
python src/experiments.py linear         # teste da teoria de Turing
python src/threshold_sensitivity.py      # teste dos limites de classificação
python src/make_figures.py               # gera as figuras (precisa rodar coarse e reference antes)
```

Para rodar uma simulação só:

```python
import sys; sys.path.insert(0, "src")
from rd import Config, simulate
import matplotlib.pyplot as plt

campos = simulate(F=0.038, k=0.065, seed=0, cfg=Config(), times=[20000])
plt.imshow(campos[20000], cmap="magma")
plt.show()
```

## Para repetir os mesmos resultados

A semente do sorteio é o número da repetição (0, 1, 2, ...). Ela é a mesma para todos os pares (F, k),
então as comparações são justas. A versão em C e a versão em NumPy dão o mesmo resultado (diferença menor que 1e-9).
Os arquivos grandes com os campos (`*_fields.npz`, cerca de 57 MB) não estão no repositório.
Eles são criados por `experiments.py coarse` e `experiments.py reference`.

## Referências

- Turing, A. M. The chemical basis of morphogenesis. *Philos. Trans. R. Soc. Lond. B* 237, 37–72 (1952).
- Gray, P. & Scott, S. K. Autocatalytic reactions in the isothermal, continuous stirred tank reactor. *Chem. Eng. Sci.* 39, 1087–1097 (1984).
- Pearson, J. E. Complex patterns in a simple system. *Science* 261, 189–192 (1993).
- Kondo, S. & Miura, T. Reaction-diffusion model as a framework for understanding biological pattern formation. *Science* 329, 1616–1620 (2010).
