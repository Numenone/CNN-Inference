# Frontend - Runeterra Region Oracle

Página web temática de League of Legends para usar a API de inferência CNN visualmente. O usuário envia uma splash art, chuta qual é a região do campeão, e a IA responde com sua predição. A interface mostra se houve **convergência** (você concorda com a IA) ou **divergência**.

---

## Estrutura

```txt
cnn-node-api/
├── server.js              # Express + worker Python (já serve o frontend)
├── public/
│   └── index.html         # Página única (HTML + CSS + JS embutidos)
├── models_saved/
│   └── model.pth
└── ...
```

O frontend é um único arquivo estático servido pelo Express via `app.use(express.static(...))`. Não tem build, bundler, nem dependências de front — abre direto no navegador.

---

## Pré-requisitos

A API precisa estar rodando. Se ainda não rodou, siga o [README.md](README.md) principal (passos 1 a 5):

1. `npm install`
2. Criar venv Python e `pip install -r requirements.txt`
3. Copiar o modelo treinado pra `models_saved/model.pth`
4. `npm start`

---

## 1. Subir a API com o frontend

### Windows PowerShell

```powershell
$env:PYTHON_CMD = ".\.venv\Scripts\python.exe"
npm start
```

### Linux/macOS

```bash
source .venv/bin/activate
npm start
```

Saída esperada:

```txt
API iniciada com modelo carregado.
Dispositivo usado pelo PyTorch: cpu
Classes carregadas: ["bandle-city","bilgewater","demacia",...]

Servidor rodando em: http://localhost:3000
Endpoint de inferência: POST http://localhost:3000/infer
```

---

## 2. Abrir o frontend

Com a API rodando, acesse no navegador:

```txt
http://localhost:3000
```

O Express serve `public/index.html` automaticamente na rota `/`.

---

## 3. Fluxo de uso

1. **Enviar a splash art**: arraste a imagem (ou clique pra escolher) na zona com o hexágono dourado. Formatos aceitos: JPEG, PNG, WEBP, BMP. Tamanho máximo: 8 MB.

2. **Palpitar a região**: aparece um grid com as 13 regiões de Runeterra (Bandle City, Bilgewater, Demacia, Freljord, Ionia, Ixtal, Mount Targon, Noxus, Piltover, Shadow Isles, Shurima, Void, Zaun). Clique numa pra selecionar — vai destacar em dourado.

3. **Consultar Oráculo**: o botão vira clicável depois que tem imagem + palpite. Ao clicar, mostra um loader (runas girando) enquanto a API processa.

4. **Ver o resultado**:
   - **Badge "Convergência"** (verde) se seu palpite bate com a IA, **"Divergência"** (vermelho) se não bate.
   - Seu palpite × Veredito da IA lado a lado, cada um com a cor da sua região.
   - Top-3 regiões mais prováveis com barras animadas de confiança.
   - Botão "Testar outra splash art" pra recomeçar.

---

## 4. Como o frontend conversa com a API

O JS faz um `fetch` simples:

```js
const formData = new FormData();
formData.append("image", currentFile);

const res = await fetch("/infer", {
  method: "POST",
  body: formData
});
```

A resposta segue o formato documentado no [README.md](README.md) seção 8:

```json
{
  "ok": true,
  "predictedClass": "freljord",
  "predictedIndex": 3,
  "confidence": 0.8421,
  "topPredictions": [
    { "class": "freljord", "index": 3, "confidence": 0.8421 },
    { "class": "demacia",  "index": 2, "confidence": 0.0612 },
    { "class": "ionia",    "index": 4, "confidence": 0.0234 }
  ]
}
```

O frontend renderiza `predictedClass` no card "Veredito da IA", compara com `userGuess` pra decidir convergência/divergência, e usa `topPredictions` pras barras coloridas.

---

## 5. Customizar

### Mudar as cores das regiões

Em `public/index.html`, edite o array `REGIONS` no `<script>`:

```js
const REGIONS = [
  { id: "bandle-city", name: "Bandle City", color: "#e94e9b", glow: "#ffb8d9" },
  // ...
];
```

- `id`: precisa bater **exatamente** com o nome da classe no `classes` do checkpoint (vem do `ImageFolder` do PyTorch, em ordem alfabética).
- `color`: cor principal (usada na borda, swatch e barra).
- `glow`: cor secundária pro gradiente da barra e shadow.

### Mudar fontes

O HTML carrega Google Fonts (Cinzel + Spectral) no `<head>`. Substitua o `<link>` por outra família se quiser.

### Mudar o título / textos

Procure por "RUNETERRA REGION ORACLE", "Consultar Oráculo", etc no HTML — textos em português hard-coded.

---

## 6. Troubleshooting

**Página em branco / 404 no `/`**
A pasta `public/` precisa estar na raiz do projeto (mesmo nível que `server.js`). Verifique:

```powershell
ls public/index.html
```

Se faltar, recrie o arquivo.

**`fetch` retorna erro 400 "Nenhuma imagem foi enviada"**
O nome do campo no form precisa ser `image` (não `file`, não `imagem`). O frontend já faz isso, mas se você modificar o JS, mantenha `formData.append("image", file)`.

**Inferência retorna sempre a mesma região / confiança baixa**
Não é problema do frontend — é o modelo. A acurácia depende do treino. Refaça o treino com mais epochs em `projetinhomassa/aula9_ia_cnn_api.py` e copie o novo `.pth` pra `models_saved/model.pth`.

**Imagem grande dá erro**
Limite atual: 8 MB (configurado em `server.js`, `multer({ limits: { fileSize: 8 * 1024 * 1024 } })`). Aumente lá se precisar.

**Mudou a arquitetura do modelo e agora o `load_state_dict` falha**
A classe `CNN` no `server.js` (dentro do `PYTHON_WORKER_CODE`) precisa bater com a arquitetura treinada. Atualize lá também.

---

## 7. Checklist antes de testar

- [ ] API respondendo em `http://localhost:3000` (`Servidor rodando em:` no console).
- [ ] `POST /infer` testado isolado com `curl.exe -X POST http://localhost:3000/infer -F "image=@./teste.png"` retorna `{"ok":true,...}`.
- [ ] `public/index.html` existe e tem ~26 KB.
- [ ] Navegador abre `http://localhost:3000` e renderiza o título "RUNETERRA REGION ORACLE".
- [ ] Console do navegador (F12) sem erros vermelhos.
