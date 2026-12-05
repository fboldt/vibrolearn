# Bases de Dados

## CWRU

A base pública do *Case Western Reserve University Bearing Data Center* reúne sinais de vibração usados em pesquisas de aprendizado de máquina para diagnóstico de falhas em rolamentos. Os experimentos começaram como uma avaliação do IQ PreAlert, um sistema de monitoramento da condição dos rolamentos de motores. Os dados coletados passaram a servir de referência para o desenvolvimento de outras técnicas de diagnóstico.

A bancada experimental incluía um motor elétrico de 2 hp, um transdutor de torque, um dinamômetro e controles eletrônicos. O rolamento testado foi instalado no eixo do motor. As falhas pontuais foram produzidas por eletroerosão, com diâmetros de 0,007, 0,014, 0,021 e 0,028 polegadas.

**Figura 3 – Equipamento de aquisição da base CWRU**

![Figura 3 – CWRU](./IMG_3019.jpeg)

Fonte: Case Western Reserve University Bearing Data Center (CWRU, 2021).

Os acelerômetros foram fixados ao motor com bases magnéticas em três pontos: na extremidade de acionamento (*drive end*), na extremidade do ventilador (*fan end*) e na base do motor. A dissertação descreve aquisições a 48.000 Hz para o *drive end* e a 12.000 Hz para os demais pontos. Os registros de vibração foram processados no MATLAB e disponibilizados em arquivos `.mat`. A velocidade e a potência foram registradas manualmente.

**Tabela 5 – Condições de operação da base CWRU**

| Carga do motor (hp) | Velocidade aproximada (rpm) |
| ---: | ---: |
| 0 | 1.797 |
| 1 | 1.772 |
| 2 | 1.750 |
| 3 | 1.730 |

Fonte: Case Western Reserve University Bearing Data Center (CWRU, 2021).

## MFPT

A base pública MFPT faz parte da *Condition Based Maintenance Fault Database*, uma coleção criada para apoiar pesquisas de manutenção baseada em condição. A coleção inclui dados de componentes como rolamentos e engrenagens. Os ensaios da base de rolamentos utilizaram modelos NICE com os parâmetros da Tabela 6.

**Tabela 6 – Parâmetros dos rolamentos da base MFPT**

| Parâmetro | Valor |
| --- | ---: |
| Diâmetro da esfera | 0,235 |
| Diâmetro efetivo do rolamento | 1,245 |
| Número de elementos | 8 |
| Ângulo de contato | 0 |

Fonte: Bechhoefer (2013).

A base contém três aquisições em condição normal, dez com falha na pista externa e sete com falha na pista interna. Também inclui três registros de equipamentos em operação real. A dissertação excluiu esses três registros da análise porque o tipo de falha não foi detalhado.

**Tabela 7 – Aquisições da base MFPT consideradas na análise**

| ID | Condição | Carga (lb) | Rotação (Hz) | Taxa de amostragem (amostras/s) | Duração (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Normal | 270 | 25 | 97.656 | 6 |
| 2 | Normal | 270 | 25 | 97.656 | 6 |
| 3 | Normal | 270 | 25 | 97.656 | 6 |
| 4 | Falha na pista externa | 270 | 25 | 97.656 | 6 |
| 5 | Falha na pista externa | 270 | 25 | 97.656 | 6 |
| 6 | Falha na pista externa | 270 | 25 | 97.656 | 6 |
| 7 | Falha na pista externa | 25 | 25 | 48.828 | 3 |
| 8 | Falha na pista externa | 50 | 25 | 48.828 | 3 |
| 9 | Falha na pista externa | 100 | 25 | 48.828 | 3 |
| 10 | Falha na pista externa | 150 | 25 | 48.828 | 3 |
| 11 | Falha na pista externa | 200 | 25 | 48.828 | 3 |
| 12 | Falha na pista externa | 250 | 25 | 48.828 | 3 |
| 13 | Falha na pista externa | 300 | 25 | 48.828 | 3 |
| 14 | Falha na pista interna | 0 | 25 | 48.828 | 3 |
| 15 | Falha na pista interna | 50 | 25 | 48.828 | 3 |
| 16 | Falha na pista interna | 100 | 25 | 48.828 | 3 |
| 17 | Falha na pista interna | 150 | 25 | 48.828 | 3 |
| 18 | Falha na pista interna | 200 | 25 | 48.828 | 3 |
| 19 | Falha na pista interna | 250 | 25 | 48.828 | 3 |
| 20 | Falha na pista interna | 300 | 25 | 48.828 | 3 |

Fonte: Bechhoefer (2013).

## Paderborn

A Universidade de Paderborn disponibilizou esta base como referência para pesquisas sobre monitoramento e diagnóstico de falhas em rolamentos. A bancada utilizada nos ensaios incluía um motor elétrico, um medidor de torque, um módulo para instalação do rolamento testado, um volante de inércia e um motor de carga.

**Figura 4 – Equipamento de aquisição da base Paderborn**

![Figura 4 – Paderborn](./IMG_3037.jpeg)

Fonte: Universidade de Paderborn (LESSMEIER et al., 2016).

Os experimentos envolveram 32 rolamentos. Seis estavam em condição normal, 12 tinham danos introduzidos artificialmente e 14 apresentavam danos obtidos em ensaios de duração.

**Tabela 8 – Rolamentos da base Paderborn**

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

**Tabela 9 – Condições de operação da base Paderborn**

| Condição | Rotação (rpm) | Carga (N·m) | Força (N) |
| ---: | ---: | ---: | ---: |
| 1 | 1.500 | 0,7 | 1.000 |
| 2 | 900 | 0,7 | 1.000 |
| 3 | 1.500 | 0,1 | 1.000 |
| 4 | 1.500 | 0,7 | 400 |

Fonte: Universidade de Paderborn (LESSMEIER et al., 2016).

A dissertação utilizou 2.240 das 2.560 aquisições. Os rolamentos KB23, KB24 e KB27 foram excluídos por apresentarem dois tipos de falha simultaneamente, pois o estudo adotou uma classe por amostra. O rolamento KA08 também foi excluído porque parte dos registros de uma das condições de operação estava corrompida.

## Ottawa

A base Ottawa foi desenvolvida pelo Departamento de Engenharia Mecânica da Universidade de Ottawa, no Canadá. Sua principal característica é que a velocidade de rotação varia dentro de cada ensaio.

Os testes foram realizados em um simulador de falhas SpectraQuest MFS-PK5M. Um motor acionava o eixo e um inversor de frequência controlava sua velocidade. O eixo era apoiado por dois rolamentos ER16K. Um permanecia em condição normal e o outro era avaliado conforme a condição do ensaio. Um acelerômetro próximo ao rolamento testado media a vibração, enquanto um *encoder* registrava a velocidade de rotação.

**Figura 5 – Equipamento de aquisição da base Ottawa**

![Figura 5 – Ottawa](./IMG_3036.jpeg)

Fonte: Universidade de Ottawa (Huang e Baddour, 2018).

A base reúne 36 aquisições de 10 segundos, registradas a 200.000 Hz. Os ensaios incluíram três condições de rolamento: normal, falha na pista interna e falha na pista externa. Foram utilizados quatro perfis de rotação:

- Aumento da velocidade.
- Redução da velocidade.
- Aumento seguido de redução.
- Redução seguida de aumento.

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