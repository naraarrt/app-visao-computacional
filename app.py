# ========== IMPORTAR BIBLIOTECAS ==========
import cv2
import os
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELO_OBJETOS = os.path.join(BASE_DIR, 'models', 'MobileNetSSD_deploy.caffemodel')
CONFIG_OBJETOS = os.path.join(BASE_DIR, 'models', 'MobileNetSSD_deploy.prototxt')

CLASSES_OBJETOS = [
    'fundo', 'aviao', 'bicicleta', 'passaro', 'barco', 'garrafa', 'onibus',
    'carro', 'gato', 'cadeira', 'vaca', 'mesa', 'cachorro', 'cavalo', 'moto',
    'pessoa', 'planta', 'ovelha', 'sofa', 'trem', 'tv'
]
ANIMAIS = {'passaro', 'gato', 'vaca', 'cachorro', 'cavalo', 'ovelha'}

# ========== CARREGAR OS CLASSIFICADORES ==========
# Classificador para ROSTOS
classificador_rostos = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Classificador para OLHOS
classificador_olhos = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Classificador para SORRISOS
classificador_sorrisos = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_smile.xml'
)

# Classificador para ANIMAIS/GATOS
classificador_gatos = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalcatface_extended.xml'
)
detector_objetos = None

if os.path.exists(MODELO_OBJETOS) and os.path.exists(CONFIG_OBJETOS):
    detector_objetos = cv2.dnn.readNetFromCaffe(CONFIG_OBJETOS, MODELO_OBJETOS)

print("✓ Classificadores carregados!")

# ========== FUNÇÃO PARA DETECTAR OBJETOS ==========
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

# ========== FUNÇÃO PARA DETECTAR ==========
def detectar_tudo(caminho_imagem):
    """
    Detecta rostos, olhos e sorrisos na imagem
    """
    
    # Ler a imagem
    imagem = cv2.imread(caminho_imagem)
    
    if imagem is None:
        print(f"❌ Erro: Não foi possível carregar {caminho_imagem}")
        return
    
    # Converter para escala de cinza
    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    
    # ========== DETECTAR ROSTOS ==========
    rostos = classificador_rostos.detectMultiScale(
        imagem_cinza,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30)
    )
    
    print(f"✓ Detectados {len(rostos)} rosto(s)")

    # ========== DETECTAR ANIMAIS/GATOS ==========
    gatos = classificador_gatos.detectMultiScale(
        imagem_cinza,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    print(f"✓ Detectados {len(gatos)} gato(s)")

    # ========== DETECTAR OBJETOS E ANIMAIS ==========
    objetos = detectar_objetos(imagem)
    animais = [objeto for objeto in objetos if objeto['classe'] in ANIMAIS]

    print(f"✓ Detectados {len(objetos)} objeto(s)")
    print(f"✓ Detectados {len(animais)} animal(is)")

    for objeto in objetos:
        x1, y1, x2, y2 = objeto['caixa']
        classe = objeto['classe'].capitalize()
        confianca = int(objeto['confianca'] * 100)
        cor = (0, 165, 255)  # Laranja

        if objeto['classe'] in ANIMAIS:
            cor = (255, 180, 0)  # Azul claro

        cv2.rectangle(imagem, (x1, y1), (x2, y2), color=cor, thickness=2)
        cv2.putText(
            imagem,
            f"{classe} {confianca}%",
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=cor,
            thickness=2
        )

    for (x_gato, y_gato, largura_gato, altura_gato) in gatos:
        cv2.rectangle(
            imagem,
            (x_gato, y_gato),
            (x_gato + largura_gato, y_gato + altura_gato),
            color=(0, 255, 255),  # Amarelo
            thickness=2
        )

        cv2.putText(
            imagem,
            "Gato",
            (x_gato, y_gato - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=(0, 255, 255),
            thickness=2
        )
    
    # ========== DESENHAR ROSTOS E PROCURAR OLHOS/SORRISOS ==========
    for (x_rosto, y_rosto, largura_rosto, altura_rosto) in rostos:
        
        # Desenhar retângulo ao redor do rosto (VERDE)
        cv2.rectangle(
            imagem,
            (x_rosto, y_rosto),
            (x_rosto + largura_rosto, y_rosto + altura_rosto),
            color=(0, 255, 0),  # Verde
            thickness=2
        )
        
        # Adicionar texto "Rosto"
        cv2.putText(
            imagem,
            "Rosto",
            (x_rosto, y_rosto - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=(0, 255, 0),
            thickness=2
        )
        
        # ========== DETECTAR OLHOS DENTRO DO ROSTO ==========
        # Criar uma região de interesse (ROI) apenas do rosto
        roi_cinza = imagem_cinza[y_rosto:y_rosto + altura_rosto, 
                                 x_rosto:x_rosto + largura_rosto]
        roi_cor = imagem[y_rosto:y_rosto + altura_rosto, 
                         x_rosto:x_rosto + largura_rosto]
        
        # Procurar olhos dentro dessa região
        olhos = classificador_olhos.detectMultiScale(
            roi_cinza,
            scaleFactor=1.1,
            minNeighbors=10,
            minSize=(15, 15)
        )
        
        print(f"  └─ Olhos encontrados: {len(olhos)}")
        
        # Desenhar olhos (AZUL)
        for (x_olho, y_olho, larg_olho, alt_olho) in olhos:
            cv2.rectangle(
                roi_cor,
                (x_olho, y_olho),
                (x_olho + larg_olho, y_olho + alt_olho),
                color=(255, 0, 0),  # Azul
                thickness=2
            )
        
        # ========== DETECTAR SORRISOS DENTRO DO ROSTO ==========
        sorrisos = classificador_sorrisos.detectMultiScale(
            roi_cinza,
            scaleFactor=1.8,
            minNeighbors=20,
            minSize=(25, 25)
        )
        
        print(f"  └─ Sorrisos encontrados: {len(sorrisos)}")
        
        # Desenhar sorrisos (VERMELHO)
        for (x_sorriso, y_sorriso, larg_sorriso, alt_sorriso) in sorrisos:
            cv2.rectangle(
                roi_cor,
                (x_sorriso, y_sorriso),
                (x_sorriso + larg_sorriso, y_sorriso + alt_sorriso),
                color=(0, 0, 255),  # Vermelho
                thickness=2
            )
            
            # Adicionar emoji de felicidade
            cv2.putText(
                roi_cor,
                ":)",
                (x_sorriso, y_sorriso - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.5,
                color=(0, 0, 255),
                thickness=2
            )
    
    # Salvar resultado
    cv2.imwrite('resultado.jpg', imagem)
    print("✓ Imagem salva como 'resultado.jpg'")
    
    # Mostrar a imagem
    cv2.imshow('Deteccao de Rostos, Olhos, Sorrisos e Animais', imagem)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ========== EXECUTAR ==========
if __name__ == "__main__":
    imagem_teste = 'teste.jpg'
    
    if os.path.exists(imagem_teste):
        print(f"📷 Processando: {imagem_teste}\n")
        detectar_tudo(imagem_teste)
    else:
        print(f"❌ Arquivo '{imagem_teste}' não encontrado")
