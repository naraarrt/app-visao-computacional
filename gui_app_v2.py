# ========== IMPORTAR BIBLIOTECAS ==========
import os
import shutil

import cv2
import numpy as np
import PySimpleGUI as sg
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELO_OBJETOS = os.path.join(BASE_DIR, 'models', 'MobileNetSSD_deploy.caffemodel')
CONFIG_OBJETOS = os.path.join(BASE_DIR, 'models', 'MobileNetSSD_deploy.prototxt')

CLASSES_OBJETOS = [
    'fundo', 'aviao', 'bicicleta', 'passaro', 'barco', 'garrafa', 'onibus',
    'carro', 'gato', 'cadeira', 'vaca', 'mesa', 'cachorro', 'cavalo', 'moto',
    'pessoa', 'planta', 'ovelha', 'sofa', 'trem', 'tv'
]
ANIMAIS = {'passaro', 'gato', 'vaca', 'cachorro', 'cavalo', 'ovelha'}

ARQUIVO_PLACEHOLDER = os.path.join(BASE_DIR, 'temp_upload_placeholder.png')
ARQUIVO_PREVIEW = os.path.join(BASE_DIR, 'temp_exibicao.png')
ARQUIVO_RESULTADO_PREVIEW = os.path.join(BASE_DIR, 'temp_resultado.png')
ARQUIVO_RESULTADO = os.path.join(BASE_DIR, 'resultado_gui.jpg')

COR_FUNDO = '#f7f8fc'
COR_CARD = '#ffffff'
COR_TEXTO = '#252637'
COR_TEXTO_SUAVE = '#77798a'
COR_PRIMARIA = '#5f6df5'
COR_PRIMARIA_ESCURO = '#4754d8'
COR_BORDA = '#dde1f1'

# ========== CONFIGURAR TEMA ==========
sg.theme('LightGrey1')
sg.set_options(
    background_color=COR_FUNDO,
    element_background_color=COR_FUNDO,
    text_color=COR_TEXTO,
    font=('Helvetica', 12)
)

# ========== CARREGAR OS CLASSIFICADORES ==========
classificador_rostos = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
classificador_olhos = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)
classificador_sorrisos = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_smile.xml'
)
classificador_gatos = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalcatface_extended.xml'
)
detector_objetos = None

if os.path.exists(MODELO_OBJETOS) and os.path.exists(CONFIG_OBJETOS):
    detector_objetos = cv2.dnn.readNetFromCaffe(CONFIG_OBJETOS, MODELO_OBJETOS)

print("✓ Classificadores carregados!")

# ========== FUNÇÃO: ABRIR IMAGEM COM ROTAÇÃO CORRETA ==========
def abrir_imagem_corrigida(caminho):
    """
    Abre a imagem respeitando a orientação salva pela câmera/celular.
    """
    imagem_pil = Image.open(caminho)
    imagem_pil = ImageOps.exif_transpose(imagem_pil).convert('RGB')
    imagem_rgb = np.array(imagem_pil)
    return cv2.cvtColor(imagem_rgb, cv2.COLOR_RGB2BGR), imagem_pil

# ========== FUNÇÃO: DETECTAR OBJETOS E ANIMAIS ==========
def detectar_objetos(imagem):
    """
    Detecta objetos comuns usando um modelo MobileNet SSD.
    """
    if detector_objetos is None:
        return []

    altura, largura = imagem.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(imagem, (300, 300)),
        scalefactor=0.007843,
        size=(300, 300),
        mean=127.5
    )

    detector_objetos.setInput(blob)
    deteccoes = detector_objetos.forward()
    objetos = []

    for i in range(deteccoes.shape[2]):
        confianca = float(deteccoes[0, 0, i, 2])
        if confianca < 0.35:
            continue

        indice = int(deteccoes[0, 0, i, 1])
        if indice >= len(CLASSES_OBJETOS):
            continue

        x1, y1, x2, y2 = (
            deteccoes[0, 0, i, 3:7] *
            [largura, altura, largura, altura]
        ).astype("int")

        objetos.append({
            'classe': CLASSES_OBJETOS[indice],
            'confianca': confianca,
            'caixa': (
                max(0, x1), max(0, y1),
                min(largura - 1, x2), min(altura - 1, y2)
            )
        })

    return objetos

# ========== FUNÇÃO: PROCESSAR IMAGEM ==========
def processar_imagem(caminho):
    """
    Processa a imagem e retorna as detecções.
    """
    try:
        imagem, _ = abrir_imagem_corrigida(caminho)
    except Exception:
        return None, "Erro ao carregar imagem"

    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    rostos = classificador_rostos.detectMultiScale(
        imagem_cinza, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30)
    )
    gatos = classificador_gatos.detectMultiScale(
        imagem_cinza, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    objetos = detectar_objetos(imagem)
    animais = [objeto for objeto in objetos if objeto['classe'] in ANIMAIS]

    contador_olhos = 0
    contador_sorrisos = 0

    for objeto in objetos:
        x1, y1, x2, y2 = objeto['caixa']
        classe = objeto['classe'].capitalize()
        confianca = int(objeto['confianca'] * 100)
        cor = (0, 165, 255)

        if objeto['classe'] in ANIMAIS:
            cor = (255, 180, 0)

        cv2.rectangle(imagem, (x1, y1), (x2, y2), color=cor, thickness=2)
        cv2.putText(
            imagem, f"{classe} {confianca}%",
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5, color=cor, thickness=2
        )

    for (x_gato, y_gato, larg_gato, alt_gato) in gatos:
        cv2.rectangle(
            imagem,
            (x_gato, y_gato),
            (x_gato + larg_gato, y_gato + alt_gato),
            color=(0, 255, 255),
            thickness=2
        )
        cv2.putText(
            imagem, "Gato",
            (x_gato, y_gato - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5, color=(0, 255, 255), thickness=2
        )

    for (x_rosto, y_rosto, larg_rosto, alt_rosto) in rostos:
        cv2.rectangle(
            imagem,
            (x_rosto, y_rosto),
            (x_rosto + larg_rosto, y_rosto + alt_rosto),
            color=(0, 255, 0),
            thickness=2
        )
        cv2.putText(
            imagem, "Rosto",
            (x_rosto, y_rosto - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5, color=(0, 255, 0), thickness=2
        )

        roi_cinza = imagem_cinza[y_rosto:y_rosto + alt_rosto,
                                 x_rosto:x_rosto + larg_rosto]
        roi_cor = imagem[y_rosto:y_rosto + alt_rosto,
                         x_rosto:x_rosto + larg_rosto]

        olhos = classificador_olhos.detectMultiScale(
            roi_cinza, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15)
        )
        contador_olhos += len(olhos)

        for (x_olho, y_olho, larg_olho, alt_olho) in olhos:
            cv2.rectangle(
                roi_cor, (x_olho, y_olho),
                (x_olho + larg_olho, y_olho + alt_olho),
                color=(255, 0, 0), thickness=2
            )

        sorrisos = classificador_sorrisos.detectMultiScale(
            roi_cinza, scaleFactor=1.8, minNeighbors=20, minSize=(25, 25)
        )
        contador_sorrisos += len(sorrisos)

        for (x_sorriso, y_sorriso, larg_sorr, alt_sorr) in sorrisos:
            cv2.rectangle(
                roi_cor, (x_sorriso, y_sorriso),
                (x_sorriso + larg_sorr, y_sorriso + alt_sorr),
                color=(0, 0, 255), thickness=2
            )
            cv2.putText(
                roi_cor, ":)",
                (x_sorriso, y_sorriso - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.5, color=(0, 0, 255), thickness=2
            )

    cv2.imwrite(ARQUIVO_RESULTADO, imagem)

    info = (
        f"Resultado: {len(rostos)} rosto(s), {contador_olhos} olho(s), "
        f"{contador_sorrisos} sorriso(s), {len(animais)} animal(is) e "
        f"{len(objetos)} objeto(s)."
    )
    return ARQUIVO_RESULTADO, info

# ========== FUNÇÃO: CONVERTER IMAGEM PARA EXIBIÇÃO ==========
def converter_para_exibicao(caminho, destino, tamanho=(560, 390)):
    """
    Converte imagem para exibição mantendo a rotação correta.
    """
    _, imagem = abrir_imagem_corrigida(caminho)
    imagem.thumbnail(tamanho)

    tela = Image.new('RGB', tamanho, '#f3f5fb')
    x = (tamanho[0] - imagem.width) // 2
    y = (tamanho[1] - imagem.height) // 2
    tela.paste(imagem, (x, y))
    tela.save(destino)
    return destino

# ========== FUNÇÃO: PLACEHOLDER ==========
def criar_placeholder():
    largura, altura = 560, 390
    img = Image.new('RGB', (largura, altura), '#f3f5fb')
    desenho = ImageDraw.Draw(img)

    def fonte(tamanho, negrito=False):
        if negrito:
            caminhos = [
                '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
                '/System/Library/Fonts/Supplemental/Arial.ttf',
                '/Library/Fonts/Arial.ttf'
            ]
        else:
            caminhos = [
                '/System/Library/Fonts/Supplemental/Arial.ttf',
                '/Library/Fonts/Arial.ttf',
                '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
            ]
        for caminho_fonte in caminhos:
            if os.path.exists(caminho_fonte):
                try:
                    return ImageFont.truetype(caminho_fonte, tamanho)
                except OSError:
                    continue
        return ImageFont.load_default()

    fonte_titulo = fonte(24, negrito=True)
    fonte_texto = fonte(17)
    fonte_suave = fonte(15)

    def texto_centralizado(y, texto, fill, font):
        caixa = desenho.textbbox((0, 0), texto, font=font)
        texto_largura = caixa[2] - caixa[0]
        desenho.text(((largura - texto_largura) // 2, y), texto, fill=fill, font=font)

    desenho.rounded_rectangle(
        (16, 16, largura - 16, altura - 16),
        radius=16,
        outline=COR_BORDA,
        width=2
    )

    desenho.ellipse((244, 105, 316, 177), fill='#e4e7fb', outline=COR_PRIMARIA, width=2)
    desenho.line((280, 124, 280, 158), fill=COR_PRIMARIA, width=4)
    desenho.line((263, 141, 297, 141), fill=COR_PRIMARIA, width=4)

    texto_centralizado(205, "Adicione uma imagem", COR_TEXTO, fonte_titulo)
    texto_centralizado(240, "Clique no + ou em Escolher imagem", COR_TEXTO_SUAVE, fonte_texto)
    texto_centralizado(268, "Formatos aceitos: JPG, JPEG ou PNG", COR_TEXTO_SUAVE, fonte_suave)

    img.save(ARQUIVO_PLACEHOLDER)
    return ARQUIVO_PLACEHOLDER

criar_placeholder()

# ========== LAYOUT DA GUI ==========
botao_principal = {
    'button_color': ('white', COR_PRIMARIA),
    'mouseover_colors': ('white', COR_PRIMARIA_ESCURO),
    'border_width': 0
}

botao_secundario = {
    'button_color': (COR_PRIMARIA, '#eef0ff'),
    'mouseover_colors': (COR_PRIMARIA_ESCURO, '#e6e9ff'),
    'border_width': 0
}

layout = [
    [
        sg.Push(background_color=COR_FUNDO),
        sg.Column(
            [
                [
                    sg.Text(
                        'Reconhecimento de Imagens',
                        font=('Helvetica', 22, 'bold'),
                        text_color=COR_TEXTO,
                        background_color=COR_CARD
                    )
                ],
                [
                    sg.Text(
                        'Escolha uma foto e veja o que o app consegue identificar.',
                        font=('Helvetica', 12),
                        text_color=COR_TEXTO_SUAVE,
                        background_color=COR_CARD
                    )
                ],
                [
                    sg.Image(
                        filename=ARQUIVO_PLACEHOLDER,
                        key='-IMAGEM-',
                        enable_events=True,
                        background_color=COR_CARD,
                        pad=((0, 0), (18, 16))
                    )
                ],
                [
                    sg.Text(
                        'Clique no + ou no botão abaixo para começar.',
                        key='-STATUS-',
                        size=(62, 2),
                        justification='center',
                        text_color=COR_TEXTO_SUAVE,
                        background_color=COR_CARD
                    )
                ],
                [
                    sg.Button('Escolher imagem', key='-CARREGAR-', size=(20, 2), **botao_principal),
                    sg.Button('Salvar resultado', key='-SALVAR-', size=(18, 2), disabled=True, **botao_secundario)
                ]
            ],
            background_color=COR_CARD,
            pad=(28, 24),
            element_justification='center'
        ),
        sg.Push(background_color=COR_FUNDO)
    ]
]

# ========== CRIAR JANELA ==========
janela = sg.Window(
    'Visão Computacional App',
    layout,
    background_color=COR_FUNDO,
    margins=(26, 26),
    finalize=True
)

imagem_carregada = None
resultado_processado = False

# ========== LOOP PRINCIPAL ==========
while True:
    evento, valores = janela.read()

    if evento == sg.WINDOW_CLOSED:
        break

    if evento in ('-CARREGAR-', '-IMAGEM-'):
        caminho = sg.popup_get_file(
            'Selecione uma imagem',
            file_types=(('Imagens', '*.jpg *.jpeg *.png'), ('Todos', '*.*'))
        )

        if caminho:
            try:
                imagem_carregada = caminho
                resultado_processado = False
                janela['-SALVAR-'].update(disabled=True)
                janela['-STATUS-'].update('Carregando a imagem selecionada...')
                janela.refresh()

                converter_para_exibicao(caminho, ARQUIVO_PREVIEW)
                janela['-IMAGEM-'].update(filename=ARQUIVO_PREVIEW)
                janela['-STATUS-'].update('Analisando rostos, sorrisos, objetos e animais...')
                janela.refresh()

                resultado, info = processar_imagem(caminho)

                if resultado:
                    converter_para_exibicao(resultado, ARQUIVO_RESULTADO_PREVIEW)
                    janela['-IMAGEM-'].update(filename=ARQUIVO_RESULTADO_PREVIEW)
                    janela['-STATUS-'].update(info)
                    janela['-SALVAR-'].update(disabled=False)
                    resultado_processado = True
                else:
                    janela['-STATUS-'].update(info)
            except Exception as e:
                janela['-STATUS-'].update('Não foi possível abrir essa imagem. Tente outro arquivo.')
                sg.popup_error(f'Erro ao carregar: {e}')

    if evento == '-SALVAR-' and resultado_processado:
        caminho_salvar = sg.popup_get_file(
            'Salvar como:',
            save_as=True,
            default_extension='.jpg',
            file_types=(('JPEG', '*.jpg'), ('PNG', '*.png'))
        )

        if caminho_salvar:
            try:
                extensao = os.path.splitext(caminho_salvar)[1].lower()
                if extensao == '.png':
                    Image.open(ARQUIVO_RESULTADO).save(caminho_salvar, format='PNG')
                else:
                    shutil.copy(ARQUIVO_RESULTADO, caminho_salvar)
                janela['-STATUS-'].update(f'Salvo em: {caminho_salvar}')
            except Exception as e:
                sg.popup_error(f'Erro ao salvar: {e}')

janela.close()
