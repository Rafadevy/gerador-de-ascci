# gerador-de-ascci

Gerador de vídeos verticais em ASCII a partir de fotos e vídeos. O programa
converte a imagem em uma grade de caracteres coloridos e aplica movimento,
iluminação e efeitos ao longo do clipe.

## Instalação

Use Python 3.10 ou superior e instale o FFmpeg com `ffmpeg` e `ffprobe`
disponíveis no `PATH`.

```sh
python -m pip install -r requirements.txt
```

## Gerar um vídeo

Crie a pasta `entrada` e coloque nela uma imagem chamada `foto.jpg`.

```sh
python ascii_.py --input entrada/foto.jpg --gerador-dinamico --ascii-v5 --cell-width 6 --cell-height 10 --black-background --loop-perfeito --out saida/foto.mp4
```

O programa cria a pasta de saída automaticamente. Use `--no-panel` para
ocultar o terminal ou `--batch entrada --out saida` no lugar de `--input`
e do arquivo de saída para processar uma pasta.

Escolha um modo de movimento por execução:

- `--gerador`: usa a luminosidade da imagem como relevo.
- `--gerador-dinamico`: recalcula o movimento conforme o ritmo definido por `--bpm`.
- `--gerador-organico`: orienta o movimento pelos contornos da imagem.

Consulte `python ascii_.py --help` para ver os formatos e efeitos disponíveis.
As pastas `entrada/` e `saida/` são locais e ficam fora do Git.
