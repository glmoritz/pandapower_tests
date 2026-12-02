# Teoria: o que está por trás do simulador

Este texto explica o problema físico e o econômico que o seu agente vai
enfrentar: como funciona uma rede de distribuição, por que o sol do meio-dia
faz a tensão subir, o que a bateria pode fazer, e o mínimo de aprendizado
por reforço para entender os notebooks. Não é preciso decorar nada; volte
aqui quando um conceito aparecer nos notebooks.

---

## 1. O problema em uma página

```
 rede de média tensão (20 kV)
        │
     [trafo 75 kVA]  20 kV → 0,4 kV
        │
        ●────●────●────●────●────●────●────●────●────●────●────●────●
        │    1    2    3    4    5    6    7    8    9   10   11   12
        trafo                    casas (vão de 40 m)               └ a sua casa
```

* Uma rua com 12 casas ligadas em fila a um transformador, por uma linha
  aérea de baixa tensão de ~480 m.
* Todas têm painel solar e bateria. É janeiro/fevereiro em Curitiba: muito sol.
* Ao meio-dia quase todas produzem mais do que consomem e **exportam** para a
  rede. Essa corrente "voltando" faz a tensão **subir**, e sobe mais no fim da
  rua, onde fica a sua casa.
* Se a tensão em **qualquer** casa passa de 1,05 pu, a Copel (neste projeto)
  **corta a exportação de todas as casas do transformador** por 1 hora. A
  energia que iria para a rede é perdida. E quem estava exportando naquele
  intervalo paga **multa** de R$ 1,00 por kWh.
* A bateria pode guardar o sol do meio-dia (o que reduz a exportação e,
  portanto, a tensão) e devolver à noite, quando a energia é mais cara.

O agente decide, a cada 15 minutos, quanto carregar ou descarregar a bateria.

---

## 2. Redes de distribuição

### 2.1 Da usina à tomada

| Nível | Tensão típica | Papel |
|---|---|---|
| Transmissão | 138 – 750 kV | leva energia das usinas até as subestações |
| Média tensão (MT), distribuição | 13,8 – 34,5 kV | percorre a cidade nos postes, no "andar de cima" |
| Baixa tensão (BT), distribuição | 220/127 V ou 380/220 V no Brasil | os fios do "andar de baixo" dos postes, que chegam às casas |

Entre a MT e a BT fica o **transformador de distribuição** (aquele cilindro
no poste). Cada um alimenta uma ou poucas ruas. Do transformador sai o
**alimentador** de BT, quase sempre **radial**: um caminho único, sem
malhas. A energia só tem uma rota entre o transformador e cada casa.

No simulador: transformador de 75 kVA, 20 kV → 0,4 kV, e linha aérea com
resistência de 0,49 Ω/km por condutor.

### 2.2 Trifásico e monofásico

A BT tem três **fases** (a, b, c) e um **neutro**. A tensão entre fase e
neutro é a **tensão de fase**; entre duas fases, a **tensão de linha**
(√3 vezes maior).

* Casas pequenas costumam ser **monofásicas**: ligadas a uma fase e ao
  neutro. No simulador os vizinhos são monofásicos, distribuídos em rodízio
  pelas fases a, b, c.
* A sua casa é **trifásica**: consumo, painel e bateria dividem a potência
  pelas três fases.

Como cada fase tem casas diferentes, as três fases ficam **desequilibradas**:
correm correntes diferentes, passa corrente pelo neutro, e cada fase tem
uma tensão diferente. Por isso o simulador usa um fluxo de potência
**trifásico** (`runpp_3ph` do pandapower), e a observação traz a tensão das
três fases.

> **Tensões do simulador.** A rede do simulador usa parâmetros europeus
> (400 V entre fases, 230 V fase-neutro), herdados do projeto de pesquisa
> original. Isso não muda nada no problema, porque trabalhamos em pu (abaixo).

### 2.3 Por unidade (pu)

Em vez de volts, usamos a tensão dividida pela tensão nominal:

$$V_{pu} = \frac{V}{V_{nominal}}$$

1,00 pu = tensão nominal; 1,05 pu = 5% acima. Com 230 V nominais, 1,05 pu =
241,5 V. A vantagem é comparar redes diferentes sem fazer conta.

### 2.4 Limites de tensão (PRODIST)

A ANEEL define as faixas de tensão no **PRODIST, Módulo 8**. Para a baixa
tensão:

| Faixa | Tensão (pu) | No simulador |
|---|---|---|
| Adequada | 0,92 – 1,05 | ok |
| Precária | 1,05 – 1,06 (ou 0,87 – 0,92) | a Copel corta a exportação |
| Crítica | acima de 1,06 (ou abaixo de 0,87) | idem |

Tensão alta demais encurta a vida de aparelhos e pode queimá-los. A
distribuidora é obrigada a manter a tensão na faixa adequada e paga
compensação aos consumidores quando não consegue.

---

## 3. Por que a tensão sobe

### 3.1 Queda (e subida) de tensão num cabo

Todo cabo tem resistência $R$ e reatância $X$. Quando passa corrente, a
tensão muda ao longo do cabo. Uma aproximação muito usada:

$$\Delta V \approx \frac{R \cdot P + X \cdot Q}{V}$$

onde $P$ e $Q$ são as potências ativa e reativa que passam pelo cabo, no
sentido do transformador para a casa.

* **Sem painel solar**, a energia vai do transformador para as casas
  ($P > 0$): a tensão **cai** ao longo da rua. Foi para isso que as redes
  foram projetadas, e por isso o transformador costuma ser ajustado um pouco
  acima de 1 pu.
* **Com muito painel solar ao meio-dia**, a energia volta das casas para o
  transformador ($P < 0$): a tensão **sobe** ao longo da rua.

Em BT, $R$ é maior que $X$, então quem manda é a potência ativa $P$. É
exatamente a potência que o painel e a bateria controlam.

### 3.2 Por que o fim da rua é o pior lugar

A corrente se acumula: o primeiro vão de cabo (perto do transformador)
carrega a exportação de todas as 12 casas; o último, só a da casa 12. A
tensão em cada casa é a do transformador mais todas as subidas dos vãos
anteriores. A casa do fim da rua soma todas.

**Uma conta aproximada.** Imagine as 12 casas exportando 4 kW cada, ou
seja 48 kW, 16 kW por fase. A 230 V, isso dá ~70 A por fase no primeiro vão,
diminuindo até ~6 A no último. Cada vão de 40 m tem
$0{,}49 \times 0{,}04 \approx 0{,}02\ \Omega$. Somando os 12 vãos:

$$\Delta V \approx 0{,}02\ \Omega \times (70 + 64 + \dots + 6)\ \text{A} \approx 0{,}02 \times 455 \approx 9\ \text{V} \approx 4\%$$

Some o transformador (~0,5%) e o desequilíbrio entre fases (corrente no
neutro), e o fim da rua passa facilmente de 1,05 pu. É o que você verá no
notebook 01.

### 3.3 O que reduz a subida

| Medida | Efeito | Quem faz |
|---|---|---|
| Exportar menos no pico (guardar na bateria, consumir mais) | reduz $P$ | **o seu agente** |
| Absorver reativo (inversor com $Q < 0$) | reduz o termo $X \cdot Q$ | não modelado |
| Baixar o tap do transformador | baixa a tensão da rua toda | a distribuidora |
| Trocar o cabo por um mais grosso, ou um transformador maior | reduz $R$ | a distribuidora, e é caro |
| Cortar a exportação | resolve, mas perde energia | os inversores / a Copel |

A quantidade de geração solar que uma rede aguenta sem violar limites se
chama **capacidade de hospedagem** (*hosting capacity*). Baterias bem
controladas aumentam essa capacidade sem obra na rede.

---

## 4. Energia solar fotovoltaica

### 4.1 Irradiância e potência

* **Irradiância** $G$ [W/m²]: a potência do sol que chega numa superfície.
  Ao meio-dia de céu limpo, ~1000 W/m². Nuvens fazem ela variar muito em
  minutos.
* **Potência de pico** [kWp]: a potência que o painel entrega nas condições
  padrão de teste (1000 W/m², 25 °C). Um painel de 5 kWp entrega ~5 kW ao
  meio-dia de céu limpo.

O simulador usa o modelo mais simples possível:

$$P_{PV} = P_{pico} \times \frac{G}{1000\ \text{W/m}^2}$$

Na vida real a potência é um pouco menor (temperatura, sujeira, perdas no
inversor), mas a forma é a mesma.

### 4.2 Quanta energia por dia

Somando a irradiância ao longo do dia, temos a energia por m²; dividindo por
1000 W/m², as **horas de sol pleno** (HSP). No cenário (Curitiba,
janeiro–fevereiro) a média é ~5,3 HSP. Logo:

$$E_{dia} \approx P_{pico} \times HSP = 5\ \text{kWp} \times 5{,}3\ \text{h} \approx 26\ \text{kWh/dia}$$

Uma casa do cenário consome em média 0,3 a 0,8 kW (7 a 19 kWh/dia), e
concentra o consumo de manhã cedo e à noite. Ou seja: **produz bem mais do
que consome, e no horário errado.**

### 4.3 O inversor

Painel e bateria geram corrente contínua (CC); a casa e a rede usam
corrente alternada (CA). O **inversor** faz a conversão. Na sua casa, um só
inversor híbrido liga painel, bateria e rede. Ele também tem proteções: se
a tensão da rede fica alta demais, desliga a injeção (norma ABNT NBR 16149).
O "corte da Copel" do simulador é uma versão simplificada disso.

---

## 5. Baterias

| Grandeza | Unidade | Sua casa | Vizinhos |
|---|---|---|---|
| Capacidade (energia que cabe) | kWh | 13,5 | 5 |
| Potência máxima de carga | kW | 8,0 | 3,0 |
| Potência máxima de descarga | kW | 11,5 | 4,3 |
| Estado de carga (SOC) | % ou fração | 0 – 100% | idem |

**Eficiência.** Guardar e devolver energia tem perdas. No simulador, a
carga tem 95% de eficiência e a descarga, 90%: de cada 1 kWh que você
guarda, volta ~0,86 kWh. Por isso guardar energia só compensa se ela valer
mais quando você a usar (ou se de outro modo ela seria perdida no corte).

**De onde vem a carga.** Quando o agente manda carregar, o que o painel não
cobre vem da rede: a bateria pode ser carregada com energia comprada da
Copel. A política duilio nunca faz isso; o seu agente pode fazer, se valer a
pena.

**A política duilio** (a regra fixa dos vizinhos): carrega com todo o
excedente do painel assim que ele aparece, descarrega sempre que a casa
consome mais do que produz. Parece sensato, mas a bateria fica cheia no
meio da manhã, e no pico do meio-dia, quando a tensão é mais alta, não
sobra espaço para guardar nada.

---

## 6. Dinheiro: tarifa e exportação

### 6.1 Tarifa Branca (Copel)

| Posto | Horário (dias úteis) | Preço de compra (R$/kWh) |
|---|---|---|
| Fora de ponta | demais horários | 0,634 |
| Intermediário | 16h–18h e 21h–22h | 0,913 |
| Ponta | 18h–21h | 1,373 |

Sábados, domingos e feriados nacionais são fora de ponta o dia todo. (A
tarifa convencional, sem horário, seria R$ 0,768/kWh.)

### 6.2 Energia exportada

No Brasil, a geração distribuída segue a Lei 14.300/2022 (sistema de
compensação de energia), que é complicada. No simulador usamos uma regra
simples: **a energia exportada vale 70% do preço de compra daquele
horário**.

Repare na consequência: exportar ao meio-dia rende R$ 0,44/kWh; exportar na
ponta rende R$ 0,96/kWh. Guardar o sol do meio-dia e devolver na ponta é bom
negócio, mesmo com as perdas da bateria, e ainda baixa a tensão ao
meio-dia.

### 6.3 O corte da Copel (regra deste projeto)

Esta regra é **inventada para o projeto**, inspirada na proteção dos
inversores:

* A cada 15 minutos, a Copel olha a tensão de todas as casas do
  transformador.
* Se alguma fase de **qualquer casa** passou de **1,05 pu**, a exportação de
  **todas as casas da rua** fica **bloqueada por 1 hora**.
* Durante o bloqueio, o painel ainda alimenta a casa e a bateria, mas o
  excedente é perdido (*curtailment*).
* Além disso, a Copel **multa em R$ 1,00 cada kWh exportado** no intervalo
  em que a tensão passou do limite. Pagam só as casas que estavam exportando;
  quem estava consumindo ou carregando a bateria não paga nada.

A multa usa só o que o medidor mede (energia exportada e tensão), como uma
regra real teria de fazer. Ela vale a qualquer hora: sem ela, provocar
sobretensão à noite, descarregando a bateria para vender na ponta, sairia
quase de graça, porque à noite não há sol para ser cortado.

**Por que a rua inteira?** A sobretensão é causada pelo conjunto das casas,
mas aparece quase sempre no fim da rua. Se só a casa que passou do limite
fosse cortada, as casas do começo da rua nunca seriam punidas e não teriam
motivo nenhum para ajudar. Com o corte coletivo, todo mundo sob o mesmo
transformador tem interesse em evitar a sobretensão. (A regra antiga,
casa a casa, continua disponível para comparação: `utility={"scope": "house"}`
no notebook 01.)

**O sinal da rua.** Para que as casas possam se coordenar, a Copel divulga a
cada 15 minutos três números, que entram na observação do agente:

| Sinal | Significado |
|---|---|
| `street_v_max_prev` | a maior tensão da rua no passo anterior |
| `street_frac_curtailed` | a fração das casas cortadas agora |
| `street_mean_soc` | quanto as baterias da rua estão cheias, em média |

Com isso uma casa pode, por exemplo, aprender que "se a tensão da rua está
perto do limite e a minha bateria está mais vazia que a média, eu guardo".

---

## 7. O conflito: por que cooperar compensa

* A tensão depende do que **todas** as casas exportam, e o corte da Copel
  atinge todas ao mesmo tempo. Na etapa 1, os vizinhos seguem a política
  duilio e exportam tudo ao meio-dia; a sua bateria sozinha alivia um pouco,
  mas não resolve.
* Na etapa 2 todas as casas usam a mesma política aprendida. Se todas
  guardam um pouco do sol do meio-dia, ninguém é cortado e todos ganham.
* Mas cada casa, individualmente, tem a tentação de **pegar carona**: deixar
  as outras guardarem energia e exportar tudo. Se todas pensam assim, a
  tensão sobe e todas são cortadas. É um dilema social clássico, como a
  "tragédia dos comuns".

Duas ferramentas ajudam a cooperação: o **sinal da rua** (seção 6.3), que
permite às casas se coordenarem, e a **recompensa**. Uma recompensa que
mistura o resultado da própria casa com o da rua,

$$r_i = (1 - \alpha)\, r_{\text{casa } i} + \alpha\, \overline{r}_{\text{rua}},$$

vai de totalmente egoísta ($\alpha = 0$) a totalmente coletiva
($\alpha = 1$). Com $\alpha$ alto o agente leva em conta o efeito que causa
nos vizinhos, mas o sinal da própria ação fica diluído na média de 12 casas
e o aprendizado fica mais lento. Achar o meio-termo é parte do trabalho.

---

## 8. Aprendizado por reforço em poucas palavras

### 8.1 O ciclo

```
          ┌──────────── observação, recompensa ────────────┐
          │                                                 │
       [agente] ──────────── ação ──────────────► [ambiente: a rua]
```

A cada passo (15 min): o agente vê uma **observação**, escolhe uma
**ação**, o ambiente avança e devolve uma **recompensa** e a próxima
observação. Um **episódio** é um dia (96 passos).

| Termo | No projeto |
|---|---|
| Estado | tudo sobre a rua naquele instante (inclusive o que você não vê) |
| Observação | o que a casa sabe: tensões do passo anterior, SOC, PV, consumo, hora, preço, sinal da rua... |
| Ação | um número de −1 (descarregar ao máximo) a +1 (carregar ao máximo) |
| Recompensa | o que você definir em `student/reward.py` |
| Política $\pi$ | a função observação → ação (a sua rede neural) |

### 8.2 O objetivo: o retorno

O agente não maximiza a recompensa de agora, e sim a soma das recompensas
futuras, com desconto $\gamma$ (gama, entre 0 e 1):

$$G_t = r_t + \gamma\, r_{t+1} + \gamma^2 r_{t+2} + \dots$$

Na prática, o agente "enxerga" uns $1/(1-\gamma)$ passos à frente:

| $\gamma$ | horizonte aproximado | em tempo |
|---|---|---|
| 0,9 | 10 passos | 2,5 h |
| 0,99 | 100 passos | ~1 dia |
| 0,995 | 200 passos | ~2 dias |

Para valer a pena guardar o sol do meio-dia e vender na ponta (6 horas
depois, 24 passos), $\gamma$ precisa ser alto.

### 8.3 Valor e Q

A **função Q** $Q(s, a)$ é o retorno esperado ao fazer a ação $a$ no estado
$s$ e depois seguir a política. Se você conhece $Q$, a melhor ação é a que
tem o maior $Q$. Ela obedece à **equação de Bellman**:

$$Q(s, a) = r + \gamma \max_{a'} Q(s', a')$$

O DQN (notebook 04) treina uma rede neural para satisfazer essa equação. O
PPO (notebook 03) aprende a política diretamente.

### 8.4 Cuidados que vão aparecer

* **Explorar × aproveitar.** Sem testar ações novas, o agente nunca
  descobre que vender na ponta compensa. Daí o ε-greedy do DQN.
* **Observação parcial.** A casa não vê a rua inteira, só o resumo que a
  Copel divulga, e tudo o que ela vê é do passo anterior: precisa antecipar.
* **O agente otimiza o que você mede, não o que você quer.** Se a
  recompensa só conta dinheiro, esvaziar a bateria no fim do dia parece
  lucro (notebook 02). Toda recompensa precisa ser testada.
* **Treino × avaliação.** O agente treina em 45 dias e é avaliado em 14
  dias que nunca viu, simulados em sequência. Se ele vai bem no treino e mal
  na avaliação, decorou em vez de aprender.
* **O tamanho do episódio importa.** Com episódios de um dia, todo episódio
  começa à meia-noite com a bateria num nível sorteado, e o agente pode
  aprender vícios ligados a isso (como esvaziar a bateria à meia-noite).
  Episódios de vários dias (`--episode-days 3`) são mais parecidos com a vida
  real, mas cada um demora mais.

---

## 9. Glossário

| Termo | Significado |
|---|---|
| Alimentador | o cabo que sai do transformador e passa pelas casas |
| Barra (*bus*) | um ponto de ligação da rede (cada casa é uma barra: `bus2` ... `bus13`) |
| *Curtailment* | energia solar desperdiçada porque não pôde ser exportada |
| Fluxo de potência | o cálculo das tensões e correntes da rede, feito pelo pandapower |
| Inversor | converte CC (painel, bateria) em CA (casa, rede) |
| kW × kWh | potência (velocidade) × energia (quantidade). 2 kW durante 30 min = 1 kWh |
| kWp | potência de pico do painel |
| pu | por unidade: tensão dividida pela nominal |
| PRODIST | regras da ANEEL para a distribuição; o Módulo 8 trata da qualidade da energia |
| Prossumidor | consumidor que também produz energia |
| SOC | *state of charge*, quanto a bateria está cheia |
| Tarifa Branca | tarifa com preço diferente por horário |

---

## 10. Para saber mais

* ANEEL, **PRODIST Módulo 8** — Qualidade do Fornecimento de Energia Elétrica.
* R. Sutton e A. Barto, *Reinforcement Learning: An Introduction*, 2ª ed.
  Gratuito em <http://incompleteideas.net/book/the-book-2nd.html>.
  Capítulos 1, 3 e 6 bastam para este projeto.
* OpenAI, *Spinning Up in Deep RL*: <https://spinningup.openai.com>
  (introdução prática; a parte 1 explica DQN e PPO).
* Documentação do pandapower: <https://pandapower.readthedocs.io>.
