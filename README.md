# Detecção de Comprimidos em Cartelas (Blister) com YOLOv8

**Disciplina:** Ciência de Dados  
**Projeto 3 — Deep Learning com YOLO**

---

## Sumário

- [Sobre o Projeto](#sobre-o-projeto)
- [Motivação](#motivação)
- [Dataset](#dataset)
- [Estrutura do Repositório](#estrutura-do-repositório)
- [Requisitos](#requisitos)
- [Como Executar](#como-executar)
- [Arquitetura do Modelo](#arquitetura-do-modelo)
- [Hiperparâmetros](#hiperparâmetros)
- [Métricas de Avaliação](#métricas-de-avaliação)
- [Resultados](#resultados)
- [Inferência em Imagens Reais](#inferência-em-imagens-reais)
- [Melhorias Futuras](#melhorias-futuras)
- [Integrantes](#integrantes)

---

## Sobre o Projeto

Este projeto treina um modelo **YOLOv8n** (nano) para detectar e classificar o estado de cada célula em cartelas de comprimidos (*blister packs*), identificando se a célula contém um comprimido (`pill`) ou está vazia (`no_pill`).

As duas classes detectadas **não existem** nas 80 categorias padrão do dataset COCO, tornando esta uma tarefa inteiramente inédita para o modelo pré-treinado e exigindo fine-tuning supervisionado com dados específicos do domínio.

---

## Motivação

O monitoramento correto do consumo de medicamentos é um desafio recorrente em contextos clínicos e domiciliares. Automatizar a verificação visual de cartelas blister com visão computacional traz benefícios diretos:

- **Pacientes idosos ou com dificuldades cognitivas** podem ser alertados sobre doses esquecidas.
- **Profissionais de saúde** podem auditar a adesão ao tratamento sem inspeção manual.
- **Indústria farmacêutica** pode aplicar o sistema em controle de qualidade na linha de produção.

---

## Dataset

| Atributo | Valor |
|---|---|
| Nome | Pharma Pill Blister Inspection |
| Fonte | [Roboflow Universe](https://universe.roboflow.com/pharma-inspection-ewpw6/pharma-pill-blister-inspection/dataset/2) |
| Licença | CC BY 4.0 |
| Classes | `no_pill` (0), `pill` (1) |
| Imagens de treino | 1.770 |
| Imagens de validação | 147 |
| Resolução | 640 × 640 px |

### Pré-processamento (Roboflow)

- Auto-orientação das imagens
- Redimensionamento para 640 × 640 px

### Data Augmentation aplicado

- Flip horizontal e vertical (50% de probabilidade cada)
- Rotações de 90° aleatórias
- Crop aleatório de até 20%
- Rotação aleatória entre −15° e +15°
- Shear horizontal e vertical de até 10°
- Ajuste de brilho e exposição aleatórios
- Blur gaussiano e ruído salt-and-pepper

### Por que as classes são inéditas no COCO?

O COCO possui 80 classes genéricas (pessoas, veículos, animais, utensílios, etc.). As classes `pill` e `no_pill` no contexto específico de células de cartelas blister **não fazem parte dessas categorias**, confirmando a originalidade da tarefa e a necessidade de fine-tuning.

---

## Estrutura do Repositório

```
Projeto 3 - Deep Learning YOLO/
│
├── Projeto3_YOLO_Blister.ipynb   # Notebook principal com todo o pipeline
├── README.md                     # Este arquivo
│
├── train/                        # Dados de treinamento
│   ├── images/                   # Imagens .jpg
│   └── labels/                   # Anotações YOLO (.txt)
│
├── valid/                        # Dados de validação
│   ├── images/
│   └── labels/
│
├── data.yaml                     # Configuração original do Roboflow
└── data_fixed.yaml               # Configuração com paths absolutos (gerado pelo notebook)
```

> Após o treinamento, o Ultralytics cria automaticamente a pasta `runs/detect/blister_pill_yolov8/` com pesos, gráficos e métricas.

---

## Requisitos

| Pacote | Versão mínima |
|---|---|
| Python | 3.10+ |
| ultralytics | 8.0+ |
| torch | 2.0+ |
| opencv-python | 4.0+ |
| Pillow | 7.0+ |
| matplotlib | 3.3+ |
| PyYAML | 5.3+ |

Instalar tudo de uma vez:

```bash
pip install ultralytics torch opencv-python
```

> `ultralytics` já instala `torch`, `Pillow`, `matplotlib` e `PyYAML` como dependências.

---

## Como Executar

### Opção 1 — Google Colab (recomendado, GPU grátis)

1. Faça upload da pasta do projeto para o Google Drive
2. Abra o `Projeto3_YOLO_Blister.ipynb` com Google Colaboratory
3. Ative a GPU: **Runtime → Change runtime type → T4 GPU**
4. Adicione no início do notebook:

```python
from google.colab import drive
drive.mount('/content/drive')
import os
os.chdir('/content/drive/MyDrive/SUA-PASTA-AQUI')
```

5. **Runtime → Run all**

### Opção 2 — VS Code local

1. Instale a extensão **Jupyter** no VS Code
2. Abra o arquivo `Projeto3_YOLO_Blister.ipynb`
3. Selecione o kernel Python correto (canto superior direito → **Select Kernel**)
4. Clique em **Run All** ou rode célula por célula com `Shift+Enter`

> Sem GPU, o treino de 50 épocas pode levar entre 1 e 3 horas na CPU.

### Opção 3 — Jupyter Notebook clássico

```bash
pip install jupyter
jupyter notebook
```

---

## Arquitetura do Modelo

| Atributo | Valor |
|---|---|
| Modelo base | YOLOv8n (nano) |
| Parâmetros | ~3,2 milhões |
| Pesos iniciais | Pré-treinados no COCO (transfer learning) |
| Framework | Ultralytics 8.x |
| Tarefa | Detecção de objetos (Object Detection) |

O YOLOv8n foi escolhido por ser o modelo mais leve da família YOLOv8, adequado para treinar com recursos computacionais limitados mantendo boa qualidade de detecção.

---

## Hiperparâmetros

| Parâmetro | Valor | Justificativa |
|---|---|---|
| `epochs` | 50 | Suficiente para convergência sem overfitting excessivo |
| `imgsz` | 640 | Tamanho padrão do YOLOv8; idêntico ao pré-processamento do dataset |
| `batch` | 16 | Equilibra uso de memória GPU e estabilidade do gradiente |
| `patience` | 10 | Early stopping: para após 10 épocas sem melhora no val |
| `optimizer` | auto | Ultralytics seleciona automaticamente (SGD ou AdamW) |

---

## Métricas de Avaliação

O modelo é avaliado com as seguintes métricas no conjunto de validação:

| Métrica | Descrição |
|---|---|
| **mAP@0.5** | Mean Average Precision com limiar IoU = 0.5 |
| **mAP@0.5:0.95** | mAP com limiares IoU de 0.5 a 0.95 (métrica COCO padrão) |
| **Precision** | Proporção de detecções corretas entre todas as detecções feitas |
| **Recall** | Proporção de objetos reais corretamente detectados |

Os gráficos gerados automaticamente pelo Ultralytics incluem:
- `results.png` — curvas de loss e métricas por época
- `confusion_matrix.png` — matriz de confusão normalizada
- `PR_curve.png` — curva Precision-Recall por classe
- `F1_curve.png` — curva F1-Score por threshold de confiança

---

## Resultados

> Preencha esta seção após o treinamento com os valores reais obtidos.

| Métrica | Valor |
|---|---|
| mAP@0.5 | — |
| mAP@0.5:0.95 | — |
| Precision | — |
| Recall | — |

---

## Inferência em Imagens Reais

O notebook inclui uma seção para aplicar o modelo em fotos reais tiradas pelo grupo. Para usar:

1. Tire uma foto de uma cartela de comprimidos com o celular
2. Coloque o arquivo na mesma pasta do notebook
3. Atualize os nomes na célula da seção **5.2**:

```python
imagens_reais = [
    'foto_cartela1.jpg',
    'foto_cartela2.jpg',
]
```

O modelo exibirá as bounding boxes com classe e confiança de cada detecção.

---

## Melhorias Futuras

- Adicionar uma terceira classe `half` para comprimidos partidos ou incompletos
- Expandir o dataset com cartelas de diferentes formatos e medicamentos
- Testar versões maiores do YOLOv8 (small, medium) para maior precisão
- Adaptar o modelo para inferência em tempo real via câmera de celular
- Integrar o sistema a um aplicativo móvel para monitoramento de adesão ao tratamento

---

## Integrantes

- Nome 1
- Nome 2
- Nome 3

**Repositório GitHub:** [link aqui]
