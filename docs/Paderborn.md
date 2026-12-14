## Paderborn

A Universidade de Paderborn disponibilizou esta base como referência para pesquisas sobre monitoramento e diagnóstico de falhas em rolamentos. A bancada utilizada nos ensaios incluía um motor elétrico, um medidor de torque, um módulo para instalação do rolamento testado, um volante de inércia e um motor de carga.

**Figura 1 – Equipamento de aquisição da base Paderborn**

![Figura 1 – Paderborn](./IMG_3037.jpeg)

Fonte: Universidade de Paderborn (LESSMEIER et al., 2016).

Os experimentos envolveram 32 rolamentos. Seis estavam em condição normal, 12 tinham danos introduzidos artificialmente e 14 apresentavam danos obtidos em ensaios de duração.

**Tabela 1 – Rolamentos da base Paderborn**

| Rolamentos | Condição | Origem do dano |
| --- | --- | --- |
| K001, K002, K003, K004, K005, K006 | Normal | Não se aplica |
| KA01, KA03, KA05, KA06, KA07, KA08, KA09 | Falha no anel externo | Artificial |
| KI01, KI03, KI05, KI07, KI08 | Falha no anel interno | Artificial |
| KA04, KA15, KA16, KA22, KA30 | Falha no anel externo | Ensaio de duração |
| KI04, KI14, KI16, KI17, KI18, KI21 | Falha no anel interno | Ensaio de duração |
| KB23, KB24, KB27 | Falha nos anéis externo e interno | Ensaio de duração |

Fonte: Universidade de Paderborn (LESSMEIER et al., 2016).

Cada rolamento foi ensaiado em quatro condições de operação. Para cada combinação de rolamento e condição, foram registradas 20 aquisições de quatro segundos, a 64.000 amostras por segundo. Os registros foram disponibilizados em arquivos `.mat`.

**Tabela 2 – Condições de operação da base Paderborn**

| Condição | Rotação (rpm) | Carga (N·m) | Força (N) |
| ---: | ---: | ---: | ---: |
| 1 | 1.500 | 0,7 | 1.000 |
| 2 | 900 | 0,7 | 1.000 |
| 3 | 1.500 | 0,1 | 1.000 |
| 4 | 1.500 | 0,7 | 400 |

Fonte: Universidade de Paderborn (LESSMEIER et al., 2016).

A dissertação utilizou 2.240 das 2.560 aquisições. Os rolamentos KB23, KB24 e KB27 foram excluídos por apresentarem dois tipos de falha simultaneamente, pois o estudo adotou uma classe por amostra. O rolamento KA08 também foi excluído porque parte dos registros de uma das condições de operação estava corrompida.

## Referência principal

VENTURIM, Lúcio Antônio Stange. [Análise do viés de similaridade em diversas bases de sinais de vibração para diagnóstico de falhas em rolamentos](https://repositorio.ifes.edu.br/server/api/core/bitstreams/b8122c5a-3c94-442a-a10c-1af325ed7ea6/content). Dissertação, Instituto Federal do Espírito Santo. Seções 3.1 e 3.2.
