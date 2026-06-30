# Visão Computacional App

Aplicativo em Python para reconhecimento de imagens com interface gráfica simples.

O usuário escolhe uma imagem e o app faz a análise automaticamente, marcando na própria imagem os elementos encontrados.

## Funcionalidades

- Upload de imagem pela interface
- Correção automática da rotação da foto
- Detecção de rostos
- Detecção de olhos
- Detecção de sorrisos
- Detecção de objetos comuns
- Detecção de alguns animais, como gato, cachorro, cavalo, vaca, pássaro e ovelha
- Salvamento da imagem processada

## Tecnologias utilizadas

- Python
- OpenCV
- PySimpleGUI
- Pillow
- NumPy
- MobileNet SSD pré-treinado

## Como executar

1. Crie e ative um ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Execute a interface:

```bash
python gui_app_v2.py
```

## Estrutura principal

- `gui_app_v2.py`: versão principal com interface gráfica
- `app.py`: versão simples para testes diretos
- `models/`: arquivos do modelo pré-treinado usado para detectar objetos
- `requirements.txt`: bibliotecas necessárias para rodar o projeto

## Observação

O arquivo `.caffemodel` dentro da pasta `models/` é um arquivo binário do modelo pré-treinado. Ele não deve ser aberto ou editado como texto, mas precisa permanecer no projeto para o reconhecimento de objetos funcionar.
