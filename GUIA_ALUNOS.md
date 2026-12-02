# Prossumidor com aprendizado por reforço — guia do aluno

Você vai treinar o controlador da bateria de uma casa com painel solar
(um *prossumidor*) numa rua residencial simulada. Ao meio-dia todas as casas
exportam energia, a tensão da rua sobe, e quando qualquer casa passa de
1,05 pu a Copel corta a exportação da rua inteira e multa quem estava
exportando. Seu agente precisa aprender a usar a bateria para ganhar
dinheiro sem provocar sobretensão.

* **Etapa 1:** só a sua casa (a última da rua) aprende; os vizinhos seguem uma
  regra fixa (a "política duilio").
* **Etapa 2:** todas as casas da rua usam a política que você treinou.

Você escreve três coisas, todas na pasta `student/`:

| Arquivo | O quê |
|---|---|
| `student/reward.py` | a **recompensa**: o que o agente deve buscar |
| `student/observation.py` | (opcional) o que o agente vê |
| `student/agent.py` | o **algoritmo de aprendizado** (um DQN, com 4 partes para completar) |

Antes dos notebooks, leia o [`TEORIA.md`](TEORIA.md): redes de distribuição,
por que a tensão sobe com o sol, baterias, tarifa e o básico de aprendizado
por reforço.

O resto (`students_rl/`, `household_producer/`) é o simulador. Não precisa
mexer; se achar um erro, avise o professor.

---

## 1. Instalação (Windows)

Você precisa de:

1. **Python 3.12** — <https://www.python.org/downloads/> (versão 3.12.x).
   Na instalação, marque **"Add python.exe to PATH"**.
2. **Git** — <https://git-scm.com/download/win> (opções padrão).
3. **VS Code** — <https://code.visualstudio.com>, com as extensões
   **Python** e **Jupyter** (da Microsoft).

Depois, no **PowerShell** (menu Iniciar → "PowerShell"):

```powershell
cd ~\Documents
git clone --depth 1 -b students-rl https://github.com/glmoritz/pandapower_tests.git duilio-rl
cd duilio-rl
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-student.txt
```

A instalação baixa uns 1–2 GB (o PyTorch é grande) e leva alguns minutos.

> Se o `Activate.ps1` der erro de "execução de scripts desabilitada", rode
> uma vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` e tente de novo.

No VS Code: **File → Open Folder** → `duilio-rl`. Abra
`notebooks/00_instalacao.ipynb`, clique em **Select Kernel** (canto superior
direito) → **Python Environments** → `.venv`. Rode as células com
**Shift+Enter**. Se chegar em "Tudo certo!", está pronto.

**Linux / Mac:** igual, trocando os comandos do ambiente por
`python3.12 -m venv .venv`, `source .venv/bin/activate` e, no Linux,
`pip install torch --index-url https://download.pytorch.org/whl/cpu` antes do
`requirements-student.txt` (evita baixar a versão com CUDA, que não usamos).

---

## 2. Roteiro

Siga os notebooks em ordem (pasta `notebooks/`):

| Notebook | Conteúdo |
|---|---|
| `00_instalacao` | confere a instalação |
| `01_explorando_o_cenario` | a rua, a rede elétrica, a regra da Copel e a tarifa; rode cenários e mude parâmetros |
| `02_ambiente_e_recompensa` | o ambiente de aprendizado, políticas escritas à mão, e a **sua recompensa** |
| `03_treinando_com_ppo` | treina um agente com um algoritmo pronto (PPO) para testar a sua recompensa |
| `04_seu_dqn` | **o seu algoritmo**: complete o DQN em `student/agent.py`, com testes para cada parte |
| `05_etapa2_todos_aprendem` | todas as casas usam a sua política |

Desenvolva e teste **no seu computador**, com treinos curtos. Use o cluster
do LABIC só para os treinos longos, depois que tudo já roda.

---

## 3. Treinando pela linha de comando

Os notebooks 03–05 usam o mesmo comando que você roda no cluster. No terminal
(com o `.venv` ativado, na pasta `duilio-rl`):

```
python -m students_rl.train --stage 1 --steps 60000 --envs 4 --name teste
python -m students_rl.train --stage 1 --algo student --steps 40000 --envs 4 --name meu_dqn
python -m students_rl.train --stage 2 --envs 2 --steps 40000 --name etapa2
```

| Opção | Significado |
|---|---|
| `--stage 1` / `--stage 2` | só a sua casa aprende / todas as casas |
| `--algo ppo` (padrão) / `--algo student` | PPO pronto / o seu `student/agent.py` |
| `--steps` | quantos passos de 15 min simular no total |
| `--envs` | quantas ruas simular em paralelo (use o número de núcleos) |
| `--episode-days` | quantos dias seguidos dura cada episódio de treino (padrão 1) |
| `--name` | nome da pasta de resultados em `runs/` |

O resultado fica em `runs/<nome>/`: o agente treinado, `progress.csv`
(avaliação durante o treino) e `summary.txt` (comparação com a política
duilio nos 14 dias que o agente nunca viu, simulados em sequência, com a
bateria passando de um dia para o outro). No PPO, `model.zip` é o agente
com a **melhor** avaliação durante o treino (o último fica em
`model_last.zip`).

A principal medida é o **custo total** por casa e por dia (`total_cost_brl`):
a conta de luz (com a carga que sobrou na bateria valorizada), mais o sol
cortado pela Copel, mais a multa. Quanto menor, melhor; negativo quer dizer
que a casa ganhou dinheiro. O treino imprime essa medida a cada avaliação:

```
[  400000 steps, 6.1 min] total cost R$/day: policy 1.14 vs duilio 2.66 | fine 0.67 vs 1.36 | ...
```

---

## 4. Rodando no LABIC

O cluster do LABIC tem um guia completo: <https://labic.utfpr.edu.br/guia/>.
Aqui está só o necessário para este projeto.

### 4.1 Primeiro acesso

O professor cria a sua conta e te passa uma senha temporária. No PowerShell:

```powershell
ssh -p 8888 SEU_USUARIO@labic.utfpr.edu.br
```

No primeiro login o sistema pede para trocar a senha. **Troque com calma:** só
dá para trocar uma vez por hora; se errar, peça ao professor para resetar.

Você entra no **bastion**, uma máquina pequena só para copiar arquivos e
enviar jobs. Ali **não se roda treino**: todo processamento vai por *jobs*
do Slurm (abaixo). A imagem com o Python e as bibliotecas
(`~/images/duilio-rl.sif`) é colocada na sua conta pelo professor; confira
com `ls ~/images`.

### 4.2 Copiar o projeto para o cluster

O cluster **não tem internet** (não dá para `git clone` nem `pip install`
lá). Copie do seu computador, na pasta `duilio-rl`, **sem** a pasta `.venv`:

```powershell
ssh -p 8888 SEU_USUARIO@labic.utfpr.edu.br "mkdir -p duilio-rl"
scp -P 8888 -r students_rl student scenarios household_producer labic SEU_USUARIO@labic.utfpr.edu.br:duilio-rl/
```

Sempre que mudar a sua recompensa ou o seu agente, copie de novo a pasta
`student`:

```powershell
scp -P 8888 -r student SEU_USUARIO@labic.utfpr.edu.br:duilio-rl/
```

(Atenção: é `-P` maiúsculo no `scp` e `-p` minúsculo no `ssh`.)

### 4.3 Enviar um treino

Entre no cluster (`ssh -p 8888 ...`) e:

```bash
cd ~/duilio-rl

# 1) teste rápido na fila "debug" (2 núcleos, até 20 min)
sbatch --partition=debug --cpus-per-task=2 --mem=3G --time=00:20:00 \
       labic/train.sbatch --stage 1 --steps 20000 --evals 1 --name teste_cluster

# 2) o treino de verdade (16 núcleos, até 8 h)
sbatch labic/train.sbatch --stage 1 --steps 2000000 --name ppo_longo
sbatch labic/train.sbatch --stage 1 --algo student --steps 1000000 --name meu_dqn

# 3) etapa 2: cada núcleo simula uma rua inteira (~1 h com 16 núcleos)
sbatch labic/train.sbatch --stage 2 --steps 6000000 --name etapa2
```

O script já passa `--envs` igual ao número de núcleos do job: na etapa 1
são 16 cópias da rua, na etapa 2 são 16 ruas com 12 casas cada.

O nosso treino usa **só CPU**. O script pede núcleos na fila `l40s` mas
**não reserva GPU** (não precisamos dela). Não acrescente `--gres`.

Acompanhar:

```bash
squeue --me                          # seus jobs (R = rodando, PD = esperando)
tail -f duilio-rl-<JOBID>.out        # saída do treino (Ctrl+C para parar de olhar)
scancel <JOBID>                      # cancelar um job
```

O job continua rodando depois que você fecha o terminal.

### 4.4 Trazer os resultados

No seu computador, na pasta `duilio-rl`:

```powershell
scp -P 8888 -r SEU_USUARIO@labic.utfpr.edu.br:duilio-rl/runs/ppo_longo runs/
```

Depois use as células do notebook 03 (ou 04) com o novo nome.

### 4.5 Boa convivência no cluster

* O cluster é compartilhado com outros alunos e pesquisadores. Não deixe jobs
  esquecidos rodando; cancele o que não precisa mais.
* Teste sempre na `debug` antes de mandar um treino longo.
* Não rode nada pesado no bastion (ele derruba sessões que usam muita memória).
* Nunca escreva senhas na linha de comando: o cluster registra os comandos.

---

## 5. Problemas comuns

| Sintoma | O que fazer |
|---|---|
| `py` não é reconhecido | Reinstale o Python 3.12 marcando "Add to PATH", ou use o caminho completo do `python.exe`. |
| `pip install` falha no `torch` | Confira que o Python é 3.12 (`python --version`) e de 64 bits. |
| O notebook não acha `students_rl` | Abra a **pasta** `duilio-rl` no VS Code (não só o notebook) e escolha o kernel `.venv`. |
| Mudei `student/reward.py` e nada mudou | Salve o arquivo. Os notebooks recarregam sozinhos (`%autoreload`); no cluster, copie a pasta `student` de novo. |
| `NotImplementedError: TODO 2` | Falta completar essa parte do `student/agent.py` (notebook 04). |
| Job no cluster termina na hora | Veja o fim de `duilio-rl-<JOBID>.out`. Erro comum: a pasta `student` não foi copiada, ou a imagem não está em `~/images/`. |
| `ssh -p 8888` não conecta | A porta é 8888 (não 2222). Fora da UTFPR também funciona, sem VPN. |
