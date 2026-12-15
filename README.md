# GPT-2 em Português Brasileiro (PT-BR) — Pré-treino do Zero e Comparação Vanilla vs. SwiGLU

Implementação, pré-treino e avaliação comparativa de modelos de linguagem autoregressivos baseados na arquitetura **GPT-2 (~11,4M parâmetros)** treinados do zero em português sobre o corpus de introduções acadêmicas da UFCG. O estudo investiga o impacto da tokenização dedicada em português e compara a arquitetura **GPT-2 Vanilla (FFN GELU)** com uma variante modificada utilizando **SwiGLU**, sob orçamento fixo de tokens e precisão mista (`FP16`/`FP32`).

---

## 1. Estrutura do Repositório

```text
gpt2-ptbr/
├── checkpoints/                      # Pesos finais (.pt) mantidos localmente e hospedados externamente
│   └── .gitkeep
├── configs/                          # Configurações e hiperparâmetros versionados
│   ├── vanilla.json                  # Configuração GPT-2 Vanilla (GELU, 11,41M params)
│   └── modificado.json               # Configuração GPT-2 Modificado (SwiGLU, 11,43M params)
├── data/                             # Corpus e arrays pré-tokenizados (.txt, .npy) — ignorados no Git
│   └── .gitkeep
├── logs/                             # Logs, métricas e gráficos versionados
│   ├── comparacao_tokenizadores.json # Métricas de fertilidade e segmentação BPE
│   ├── comparacao_vanilla_swiglu.png # Curvas de perda e perplexidade (treino/validação)
│   └── tokenizer_eval.txt            # Relatório textual da avaliação do tokenizador
├── my_tokenizer_16k/                 # Tokenizador ByteLevel BPE próprio (16.000 tokens)
│   ├── merges.txt
│   ├── tokenizer.json
│   └── vocab.json
├── src/                              # Código-fonte modular
│   ├── tokenizer.py                  # Wrapper TokenizadorUFCG e cálculo de fertilidade
│   ├── model.py                      # GPTModel (Vanilla) e GPTModelSwiGLU
│   ├── train.py                      # Pipeline de pré-treino (AMP FP16/FP32, warmup + cosine decay)
│   └── generate.py                   # Decodificação autoregressiva (Greedy, Temp, Top-k, Top-p)
├── evaluate.py                       # Avaliação rigorosa de Loss, Perplexidade e BPB Exato
├── [NOME_DO_NOTEBOOK].ipynb          # Notebook completo executado no Kaggle com saídas preservadas
├── requirements.txt                  # Dependências do projeto
└── README.md                         # Relatório técnico e guia de reprodutibilidade
```

---

## 2. Reprodutibilidade e Ambiente de Execução

### Ambiente Utilizado
* **Treinamento:** Kaggle Notebook com GPU **NVIDIA Tesla T4 (16 GB VRAM)**, PyTorch com Automatic Mixed Precision (`torch.amp.autocast` em `FP16` + `GradScaler` e estados do otimizador `AdamW` em `FP32`).
* **Avaliação e Inferência:** Cálculo de **Bits-Per-Byte (BPB)** executado com *logits* convertidos explicitamente para `float32` e acumulação em `float64` para estabilidade numérica.

### Instalação Local
Para evitar o download desnecessário do TensorFlow (declarado como dependência opcional em `llms-from-scratch`), instale os pacotes em duas etapas:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps llms-from-scratch
```

### Comandos de Execução

**1. Treinamento (recomendado em GPU CUDA):**
```bash
python -m src.train --config configs/vanilla.json
python -m src.train --config configs/modificado.json
```

**2. Avaliação de Loss, Perplexidade e BPB Exato:**
```bash
python evaluate.py --config configs/vanilla.json --checkpoint checkpoints/gpt2_ptbr_rasbt.pt
python evaluate.py --config configs/modificado.json --checkpoint checkpoints/gpt2_ptbr_swiglu.pt
```

**3. Geração de Texto (Decodificação):**
```bash
# Greedy (determinístico)
python -m src.generate --config configs/modificado.json --checkpoint checkpoints/gpt2_ptbr_swiglu.pt --temperature 0.0

# Amostragem combinada (Temperature + Top-k + Top-p)
python -m src.generate --config configs/modificado.json --checkpoint checkpoints/gpt2_ptbr_swiglu.pt \
  --prompt "A engenharia de software moderna" --temperature 0.8 --top_k 40 --top_p 0.9 --seed 123
```

---

## 3. Auditoria de Checkpoints

Devido ao limite de tamanho de objetos no Git, os pesos binários `.pt` não são versionados diretamente no repositório. Os arquivos finais estão armazenados externamente e podem ser validados localmente via `sha256sum`:

| Modelo | Arquivo | Tamanho | Link Externo | Hash SHA-256 |
| :--- | :--- | :---: | :---: | :--- |
| **GPT-2 Vanilla (GELU)** | `gpt2_ptbr_rasbt.pt` | `132 MB` | `https://www.kaggle.com/code/arthurvr/gpt2-ptbr` | `5b0ded49e5fa0cd2afecd35c50c27f8b866757c6fae9c04f775e059732ab0241` |
| **GPT-2 SwiGLU** | `gpt2_ptbr_swiglu.pt` | `132 MB` | `https://www.kaggle.com/code/arthurvr/gpt2-ptbr` | `fbde96aaa1ebc5749d15dd0a903723b226d900d009ac7591bb3d4e2daceef237` |

Comando de verificação:
```bash
sha256sum checkpoints/gpt2_ptbr_rasbt.pt checkpoints/gpt2_ptbr_swiglu.pt
```

---

## 4. Análise do Tokenizador (BPE 16k vs. Referência vs. `tiktoken`)

Foi treinado um tokenizador **ByteLevel BPE** com vocabulário de `16.000` tokens (token especial `<|endoftext|>` no ID `0`) exclusivamente sobre o split de treino do corpus acadêmico da UFCG (`27.446.628` tokens no treino e `1.575.960` na validação).

| Tokenizador | Tamanho do Vocabulário | Fertilidade no Treino (tokens/palavra) | Comportamento em Português |
| :--- | :---: | :---: | :--- |
| **BPE 16k Próprio (`my_tokenizer_16k`)** | `16.000` | **`1,3749`** | Preserva radicais, sufixos nominais/verbais e vocabulário técnico-acadêmico em PT-BR |
| **BPE 16k Referência** | `16.000` | `1,3752` | Desempenho equivalente em compressão lexical sobre o domínio |
| **GPT-2 (`tiktoken` / `gpt2`)** | `50.257` | `2,4278` | Alta fragmentação sublexical por ser otimizado majoritariamente para inglês |

### Discussão Morfológica
* **Eficiência de Contexto:** O tokenizador próprio reduz a fertilidade em **~43,4%** em relação ao `tiktoken` (`1,3749` vs. `2,4278` tokens/palavra), mesmo possuindo um vocabulário mais de 3 vezes menor (`16k` vs. `50k`). Na prática, uma janela de `256` tokens no BPE 16k comporta ~186 palavras completas, contra apenas ~105 palavras no `tiktoken`.
* **Segmentação em Português:** Palavras acentuadas, flexões regulares (`desenvolvimento`, `implementação`, `metodologia`) e termos recorrentes em TCCs da UFCG são representados como unidades únicas ou divididos em fronteiras morfológicas naturais (radical + sufixo), enquanto o `tiktoken` frequentemente quebra caracteres UTF-8 acentuados em múltiplos bytes isolados.

---

## 5. Pré-treino e Comparação Arquitetural (Vanilla vs. SwiGLU)

### Configuração Experimental (Orçamento Fixo)
Ambos os modelos foram treinados exatamente sob as mesmas condições e orçamento de dados:
* **Dimensões base:** `context_length = 256`, `emb_dim = 256`, `n_heads = 4`, `n_layers = 4`, `drop_rate = 0.1`, `qkv_bias = False`.
* **Ajuste de paridade:** Na variante modificada, a FFN padrão (`emb_dim -> 4*emb_dim -> emb_dim` com GELU) foi substituída por **SwiGLU** (`(SiLU(xW_gate) ⊙ xW_up)W_down`) com `swiglu_hidden_dim = 688`, mantendo a contagem total de parâmetros pareada (~11,4M).
* **Otimização:** `AdamW` (`weight_decay = 0.1`, `peak_lr = 5e-4`, `min_lr = 1e-6`), *warmup* linear nos primeiros 5% dos passos (`251` passos) seguido de *cosine decay*, *gradient clipping* (`max_norm = 1.0`), `batch_size = 64` (`16.384` tokens/lote) por **3 épocas** (`5.025` passos = **`82.329.600` tokens vistos**).

### Resultados Quantitativos

| Métrica | GPT-2 Vanilla (GELU) | GPT-2 Modificado (SwiGLU) | Diferença (SwiGLU vs. Vanilla) |
| :--- | :---: | :---: | :---: |
| **Parâmetros Totais** | `11.414.016` | `11.425.280` | `+0,10%` (paridade controlada) |
| **Validation Loss Final** | `4.3895` | **`4.3403`** | `-0,0492` (melhor) |
| **Perplexidade (PPL)** | `80.60` | **`76.73`** | `-3,87` (`-4,80%`) |
| **BPB Exato (Validação)** | `1.2652` | **`1.2510`** | `-0,0142` bits/byte |

### Curvas de Convergência

![Curvas de Convergência Vanilla vs SwiGLU](logs/comparacao_vanilla_swiglu.png)

A variante **SwiGLU** apresentou convergência mais rápida e consistente ao longo de todas as 3 épocas, mantendo uma margem estável abaixo do modelo Vanilla tanto na perda de treino quanto na de validação. O mecanismo de portão multiplicativo (`SiLU(xW_gate) ⊙ xW_up`) permite modular dinamicamente o fluxo de informação nas camadas *Feed-Forward*, aumentando a expressividade por parâmetro sem elevar o custo de memória.

---

## 6. Análise Qualitativa das Estratégias de Decodificação

Para avaliar o comportamento gerativo dos modelos treinados, foram testadas quatro estratégias a partir de prompts típicos do domínio acadêmico:

1. **Greedy (`temperature = 0.0`):** Seleciona sempre o token de maior probabilidade ($\arg\max$). Produz estruturas sintáticas iniciais corretas, mas rapidamente entra em **loops repetitivos degenerativos** (repetindo expressões como *"o desenvolvimento de um sistema de..."*).
2. **Temperature (`T = 0.8`):** Reescalona os *logits* antes do *softmax*, suavizando a distribuição. Elimina o determinismo rígido do *Greedy* e introduz variação lexical, embora ocasionalmente amostre tokens da cauda longa com baixa coerência semântica.
3. **Top-k (`T = 0.8, k = 40`):** Trunca a amostragem aos 40 tokens mais prováveis, bloqueando ruídos da cauda longa. Melhora a fluência gramatical em português, mas pode restringir demais o vocabulário em contextos de alta incerteza.
4. **Top-p / Nucleus Sampling (`T = 0.8, p = 0.9`):** Seleciona dinamicamente o menor conjunto de tokens cuja probabilidade acumulada atinge 90%. Apresentou o **melhor equilíbrio** entre coesão sintática, aderência ao estilo acadêmico das introduções da UFCG e diversidade vocabular sem repetições travadas.

### Amostras Geradas

#### Prompt 1: `"Nos últimos anos,"`

* **GPT-2 Vanilla (`Top-p = 0.9`, `T = 0.8`):**
  > Nos últimos anos, a área de pesquisa busca trazer impactos negativos sobre os problemas do desenvolvimento de processos de avaliação do processo de tomada de decisão.
  >
  > 1.1 Objetivo geral
  >
  > O objetivo geral desta pesquisa é analisar a técnica de estudo e desenvolvimento de sistemas de controle de software e de software de engenharia, e de forma detalhada, a partir de um sistema de implementação.
  >
  > 1.2.2 Objetivos Específicos

* **GPT-2 SwiGLU (`Top-p = 0.9`, `T = 0.8`):**
  > Nos últimos anos, e consequentemente, na medida de ensino de língua materna.
  >
  > No Brasil, com o intuito de responder ao longo do ano de 2010, a escola é um dos alunos da escola com as escolas públicas e os alunos com deficiência. O professor de Sociologia se constitui em vista a necessidade de identificar e identificar e o ensino de leitura das aulas de língua portuguesa.
  >
  > Segundo Kleiman (2012),

---

#### Prompt 2: `"Este trabalho tem como objetivo"`

* **GPT-2 Vanilla (`Top-p = 0.9`, `T = 0.8`):**
  > Este trabalho tem como objetivo avaliar a eficiência de uso de dados com o problema de pesquisa.

* **GPT-2 SwiGLU (`Top-p = 0.9`, `T = 0.8`):**
  > Este trabalho tem como objetivo analisar a eficácia dos objetivos específicos:
  >
  > • Identificar o desempenho do tema, com o objetivo geral da pesquisa;
  >
  > • Verificar os indicadores da pesquisa;
  >
  > • Identificar os aspectos do trabalho e os procedimentos metodológicos para o trabalho;
  >
  > • Analisar as conclusões do trabalho.
  >
  > • Analisar o tema em uma breve contextualização acerca do estudo;
  >
  > • Compreender os conceitos teóricos, que

---

#### Prompt 3: `"No contexto brasileiro,"`

* **GPT-2 Vanilla (`Top-p = 0.9`, `T = 0.8`):**
  > No contexto brasileiro, a partir da pesquisa.
  >
  > Para o capítulo II, intitulado A pesquisa, intitulado:
  >
  > O segundo capítulo discute o conceito de formação e os instrumentos e procedimentos de pesquisa.
  >
  > O segundo capítulo, intitulado: Introdução e análise dos dados coletados, os resultados obtidos com a metodologia adotada e os conceitos básicos, a partir de um estudo, o capítulo apresenta os resultados obtidos.

* **GPT-2 SwiGLU (`Top-p = 0.9`, `T = 0.8`):**
  > No contexto brasileiro, onde se refere aos desafios enfrentados pela temática, a partir de uma pesquisa, a pesquisa foi organizada em cinco capítulos. No primeiro capítulo apresentamos a seguinte pergunta: O primeiro capítulo, intitulado “No segundo capítulo apresentamos os procedimentos metodológicos para o trabalho, a qual a pesquisa foi organizada em uma revisão, abordando os aspectos metodológicos e o aporte teórico que embasam a temática, a justificativa, abordando as considerações finais do

  
## 7. Limitações e Trabalhos Futuros

* **Capacidade Paramétrica (~11,4M):** Com 4 camadas e dimensão oculta `256`, os modelos capturam bem a sintaxe, os conectivos e o jargão acadêmico do corpus, mas não retêm conhecimento factual profundo nem sustentam coerência temática em textos longos.
* **Janela de Contexto Curta (`256` tokens):** Limita o alcance de dependências discursivas entre parágrafos.
* **Teto do Corpus e Risco de Overfitting:** Como o corpus de treino possui ~27,4M tokens, prolongar o treinamento muito além de 3–4 épocas sem aumentar o volume de dados tende a saturar o ganho em validação e induzir memorização do conjunto de treino.
* **Próximos Passos:** Aplicar *weight tying* entre `tok_emb` e `out_head` (reduzindo ~4,1M parâmetros redundantes para realocar em profundidade de camadas), testar *Rotary Position Embeddings* (RoPE) e realizar *fine-tuning* supervisionado (SFT) para tarefas de resumo ou geração de seções acadêmicas.
