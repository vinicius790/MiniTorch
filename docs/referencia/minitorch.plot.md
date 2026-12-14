# `minitorch.plot` — Gráficos SVG

Gráficos em SVG puro (sem matplotlib) e relatórios HTML.

| Nome | Tipo | Descrição |
|---|---|---|
| [`PALETTE`](#palette) | constante |  |
| [`nice_ticks`](#nice_ticks) | função | Marcas "redondas" (1, 2, 2.5, 5 × 10^k) cobrindo ``[lo, hi]``. |
| [`line_chart`](#line_chart) | função | Uma ou mais séries (dict nome → valores). ``x`` padrão: 0, 1, 2, … |
| [`scatter_chart`](#scatter_chart) | função | Pontos (N, 2), coloridos por rótulo inteiro (opcional). |
| [`bar_chart`](#bar_chart) | função | Barras verticais rotuladas (aceita valores negativos). |
| [`histogram`](#histogram) | função | Histograma de contagens (valores não finitos são descartados). |
| [`heatmap`](#heatmap) | função | Mapa de calor (ex.: matriz de confusão), branco → azul. |
| [`save_svg`](#save_svg) | função | Grava a string SVG em ``path`` (UTF-8). |
| [`html_report`](#html_report) | função | Página HTML com seções ``(título, conteúdo)``; conteúdo que começa com ``<svg`` é embutido como gráfico, o resto vira parágrafo/pre. |
| [`save_html`](#save_html) | função | Grava a página HTML em ``path`` (UTF-8). |

## Detalhes

### PALETTE

```python
PALETTE
```

### nice_ticks

```python
nice_ticks(lo: 'float', hi: 'float', n: 'int' = 5) -> 'List[float]'
```

Marcas "redondas" (1, 2, 2.5, 5 × 10^k) cobrindo ``[lo, hi]``.

### line_chart

```python
line_chart(series: 'Series', x: 'Optional[Sequence[float]]' = None, title: 'str' = '', xlabel: 'str' = '', ylabel: 'str' = '', width: 'int' = 640, height: 'int' = 360,...)
```

Uma ou mais séries (dict nome → valores). ``x`` padrão: 0, 1, 2, …

### scatter_chart

```python
scatter_chart(points: 'Union[np.ndarray, Sequence[Sequence[float]]]', labels: 'Optional[Sequence[int]]' = None, title: 'str' = '', xlabel: 'str' = '', ylabel: 'str' = '',...)
```

Pontos (N, 2), coloridos por rótulo inteiro (opcional).

### bar_chart

```python
bar_chart(values: 'Mapping[str, float]', title: 'str' = '', ylabel: 'str' = '', width: 'int' = 560, height: 'int' = 340, color: 'str' = '#0072B2') -> 'str'
```

Barras verticais rotuladas (aceita valores negativos).

### histogram

```python
histogram(values: 'Sequence[float]', bins: 'int' = 20, title: 'str' = '', xlabel: 'str' = '', width: 'int' = 560, height: 'int' = 340, color: 'str' = '#009E73') -> 'str'
```

Histograma de contagens (valores não finitos são descartados).

### heatmap

```python
heatmap(matrix: 'Union[np.ndarray, Sequence[Sequence[float]]]', row_labels: 'Optional[Sequence[str]]' = None, col_labels: 'Optional[Sequence[str]]' = None, title: '...)
```

Mapa de calor (ex.: matriz de confusão), branco → azul.

### save_svg

```python
save_svg(svg: 'str', path: 'Union[str, os.PathLike]') -> 'Path'
```

Grava a string SVG em ``path`` (UTF-8).

### html_report

```python
html_report(title: 'str', sections: 'Sequence[Tuple[str, str]]') -> 'str'
```

Página HTML com seções ``(título, conteúdo)``; conteúdo que começa com ``<svg`` é embutido como gráfico, o resto vira parágrafo/pre.

### save_html

```python
save_html(page: 'str', path: 'Union[str, os.PathLike]') -> 'Path'
```

Grava a página HTML em ``path`` (UTF-8).
