# Métodos Propostos

## Agrupamento de dados

Sinais de vibração obtidos na mesma aquisição podem gerar amostras muito parecidas. Se essas amostras forem distribuídas entre treinamento e teste, o desempenho medido pode superestimar a capacidade do modelo de diagnosticar falhas em novos dados. Esse problema é chamado de **viés de similaridade**.

O método divide cada sinal em trechos menores para obter as amostras usadas pelo classificador. Depois, essas amostras são agrupadas conforme sua origem. Na divisão entre treinamento e teste, **cada grupo fica inteiro em um só conjunto**. O critério para formar os grupos depende dos dados disponíveis em cada base.

### Agrupamento por aquisição

Os trechos extraídos de uma mesma gravação formam um grupo. Se uma aquisição for reservada para teste, nenhum trecho dela entra no treinamento. Esse critério pode ser aplicado às quatro bases.

**Figura 6 – Separação dos dados por aquisição**

![Figura 6 – Por aquisição](./IMG_3023.jpeg)

Fonte: Venturim, Figura 6 da dissertação.

### Agrupamento por condição de operação

As amostras de uma mesma condição são reunidas, mesmo quando vieram de gravações diferentes. Assim, uma condição inteira pode ser reservada para teste. A dissertação aplica essa estratégia às bases CWRU, Paderborn e Ottawa. Em Ottawa, a condição corresponde ao perfil de variação da rotação.

Na CWRU, a dissertação também considera a severidade da falha como critério de agrupamento. Nessa estratégia, os registros de rolamentos com falha são agrupados por severidade e os registros de rolamentos normais são agrupados por carga.

**Figura 7 – Separação dos dados por condição de operação**

![Figura 7 – Por condição de operação](./IMG_3033.jpeg)

Fonte: Venturim, Figura 7 da dissertação.

### Agrupamento por rolamento

A base Paderborn permite agrupar todos os registros de um mesmo rolamento físico, mesmo quando foram obtidos em diferentes aquisições ou condições de operação. Ao destinar um rolamento inteiro ao conjunto de teste, é possível avaliar o modelo com um componente cujos sinais ficaram fora do treinamento.

**Figura 8 – Separação dos dados por rolamento**

![Figura 8 – Por rolamento](./IMG_3035.jpeg)

Fonte: Venturim, Figura 8 da dissertação.

## Referência principal

VENTURIM, Lúcio Antônio Stange. [Análise do viés de similaridade em diversas bases de sinais de vibração para diagnóstico de falhas em rolamentos](https://repositorio.ifes.edu.br/server/api/core/bitstreams/b8122c5a-3c94-442a-a10c-1af325ed7ea6/content). Dissertação, Instituto Federal do Espírito Santo. Seções 3.1 e 3.2.