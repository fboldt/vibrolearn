

# CWRU

A base de daados elaborada pela *Case Western University Bearing Data Center* é pública
e tornou-se uma das principais referências para o uso em aprendizado de máquina para
detecção de falhas em rolamentos. Inicialmente os experimentos que são a fonte dos dados
foram realizados para validar uma tecnologia desenvolvida pela universidade (IQ PreAlert,
um sistema para verificação da condição dos rolamentos de motores). O experimento
evoluiu para a criação de uma base de dados voltada para o desenvolvimento de novas
técnicas para diagnóstico da condição dos rolamentos dos motores. 

Os dados foram coletados utilizando um motor elétrico de 2 hp, um transdutor de torque,
um dinamômetro e controles eletrônicos. O rolamento testado foi posicionado no eixo
do motor. Falhas pontuais foram introduzidas nos rolamentos utilizando-se eletroerosão,
com diâmetros de 0.007, 0.014, 0.021 e 0.028 polegadas. A Figura 3 exibe o equipamento
utilizado para aquisição dos dados.

Figura 3 – CWRU: Equipamento para aquisição dos dados. 

![Equipamento utilizado para a aquisição de dados da base CWRU](./cwru-equipamento.jpng)

Fonte: Case Western Reserve University Bearing Data Center (CWRU, 2021)

A base é composta de sinais vibratórios adquiridos com acelerômetros anexados com
bases magnéticas ao motor em três pontos:  * drive end, fan end*  e na base do motor. Os
dados foram coletados e posteriormente processados com o Matlab. Os arquivos estão
disponibilizados no formato do Matlab (*.mat). As frequências de aquisição dos dados
são de 48.000 Hz para o *drive end* e de 12.000 Hz para os demais. Dados de velocidade e
de potência foram coletados com o transdutor de torque e registrados manualmente. Os
dados foram registrados em 4 diferentes condições de trabalho, listadas na Tabela 5.

Tabela 5 – Condições de Operação na Base de Dados CWRU

| **Carga de motor (HP)** | **Velocidade de Aproximada**|
| --- | ---| 
|0 | 1.797 |
|1 |1.772|
| 2 |1.750|
| 3 | 1.730|

Fonte: Case Western Reserve University Bearing Data Center (CWRU, 2021)

## Referência principal

VENTURIM, Lúcio Antônio Stange. [Análise do viés de similaridade em diversas bases de sinais de vibração para diagnóstico de falhas em rolamentos](https://repositorio.ifes.edu.br/server/api/core/bitstreams/b8122c5a-3c94-442a-a10c-1af325ed7ea6/content). Dissertação, Instituto Federal do Espírito Santo. Seções 3.1 e 3.2.
