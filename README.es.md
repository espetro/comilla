<p align="center"><img src="docs/images/comilla.png" width="104" alt="Las comillas sonrientes de Comilla"></p>
<h1 align="center">Comilla</h1>
<p align="center">
  <strong>Escribe con los labios en tu Mac.</strong><br>
  Dictado en inglés · Chip de Apple · macOS 26.2 o posterior · <a href="CHANGELOG.md">v0.4.0</a><br>
  <a href="https://comilla.app/es#demo">Ver la demo</a> · <a href="README.md">English</a> · <a href="#instalación">Instalación</a> · <a href="#primer-uso">Primer uso</a>
</p>

Haz clic en un campo de texto. Pulsa <kbd>Control</kbd> + <kbd>P</kbd> y vocaliza una frase en inglés sin hablar. Comilla lee tus labios con la cámara. Escribe las palabras poco a poco donde está el cursor. Pulsa las mismas teclas para terminar. Funciona sin micrófono, sin portapapeles y sin cuenta.

<p align="center"><img src="docs/images/ready.png" width="340" alt="Ventana de Comilla con la cámara apagada y el dictado en inglés"></p>

**Función experimental.** Algunas palabras se ven iguales en los labios. La lectura en silencio es especialmente difícil. Comilla puede omitir palabras o interpretar mal una frase entera. Prueba primero con frases guardadas. Revisa el texto antes de enviarlo o ejecutar un comando. Consulta los [resultados de las pruebas](docs/evaluation.md).

## Instalación

Necesitas un Mac con chip de Apple, macOS 26.2 o posterior y una cámara. Deja 3 GB libres. La primera descarga del modelo de inglés requiere conexión a Internet y ocupa alrededor de 1 GB. Lee las [condiciones del modelo](docs/models.md). Esta versión es para investigación y estudio privado.

**[Descarga Comilla 0.4.0 para Mac](https://github.com/IgnacioNavarro/comilla/releases/download/v0.4.0/Comilla-0.4.0.dmg)** · [Verifica la descarga](SECURITY.md#verify-the-download) · [Compila desde el código fuente](#compilar-desde-el-código-fuente)

La aplicación y la imagen de disco tienen una firma de Developer ID. Apple ha notarizado ambas.

1. Guarda el texto pendiente. Sal de Comilla o de Silent Prompt si está abierto.
2. Abre `Comilla-0.4.0.dmg`. Arrastra **Comilla** a **Aplicaciones**. Expulsa la imagen de disco.
3. Abre Comilla desde Aplicaciones. Si te lo pide, pulsa **Download English · 1 GB**. Comilla verifica los archivos y prepara el modelo en tu Mac.

**La descarga para Mac solo reconoce el inglés.** El español sigue en [fase beta](docs/models.md#spanish-beta). La precisión es baja. Solo puedes probarlo si compilas la aplicación con la opción `beta`.

## Primer uso

Los botones y el dictado de esta versión están en inglés.

1. Pulsa **Continue to camera access**. Permite el acceso a la cámara.
2. Para escribir en otras aplicaciones, pulsa **Open Accessibility Settings**. Activa **Comilla** en **Ajustes del Sistema → Privacidad y seguridad → Accesibilidad**. Para practicar solo con la cámara, elige **Try in Comilla without direct typing**.
3. Pulsa **Done**. Haz clic en un campo de texto o en la línea de comandos de Orca. El primer grupo de palabras puede sustituir el texto seleccionado.
4. Pulsa **Control P** o **⌘P** (o los atajos que elijas en **Settings…**). Espera a que aparezca la imagen de tus labios. Mira a la cámara con buena luz. Vocaliza una frase corta en inglés, por ejemplo «See you tomorrow».
5. Mantén el cursor en su sitio. Haz una pausa entre frases. Pulsa de nuevo el atajo para terminar. Espera a que aparezcan las últimas palabras. Comilla nunca pulsa Intro.

**Desde la barra de menús.** Haz clic en un campo de texto. Pulsa las comillas sonrientes y elige **Start dictation**. Desde el mismo menú puedes parar el dictado, editar tus frases o repetir la configuración con **Setup…**.

Para [usar un modelo de inglés compatible](docs/models.md#custom-english-model), abre **Settings… → Advanced**. Ahí puedes volver al modelo predeterminado.

## Frases guardadas

En **Saved phrases**, escribe una frase por línea. Usa palabras para los números. Activa **Match only these phrases** y pulsa **Save**. Vocaliza una sola frase de menos de diez segundos. Haz una pausa de un segundo. Comilla intenta reconocer la frase completa y conserva la ortografía y la puntuación que guardaste. Puede elegir otra frase o descartar la entrada.

Puedes guardar hasta 50 frases de 160 caracteres por idioma. Desactiva **Match only these phrases** para volver al dictado libre.

## Si algo falla

- **Accesibilidad ya está activada.** Tras una actualización, el permiso puede corresponder a la copia anterior. En Accesibilidad, selecciona solo la entrada antigua de Comilla o Silent Prompt. Pulsa **−**. Pulsa **+**. Elige `/Applications/Comilla.app` si la instalaste desde el DMG o `~/Applications/Comilla.app` si la compilaste. Activa el interruptor. Vuelve a Comilla.
- **Has cambiado de campo.** Detén el dictado. Selecciona el campo correcto. Pulsa **Insert** en la barra flotante. Si ya no aparece, elige **Insert in a field…** en Comilla. Solo se insertan las palabras pendientes.
- **Necesitas imprimir o recuperar un comando.** Desactiva el atajo en el panel o elige otra combinación en **Settings…**. Puedes iniciar el dictado con el otro atajo o con **Start dictation**.
- **Solo funciona la vista previa.** Comprueba los permisos. Prueba con un campo de texto normal. Algunos editores no permiten escribir de esta forma.

## Compilar desde el código fuente

Instala [Xcode](https://developer.apple.com/xcode/) 26.4 o posterior con Swift 6.3 o posterior. Ábrelo y completa la configuración. Selecciona Xcode en **Settings → Locations → Command Line Tools**. Instala [uv](https://docs.astral.sh/uv/getting-started/installation/). Con Homebrew, ejecuta `brew install uv`.

[Descarga el código fuente de GitHub](https://github.com/IgnacioNavarro/comilla/archive/refs/heads/main.zip). Descomprímelo en Descargas. Sal de Comilla antes de instalar. Ejecuta estos comandos en Terminal.

```sh
cd ~/Downloads/comilla-main
Scripts/install.sh
open ~/Applications/Comilla.app
```

Si has clonado el repositorio, abre Terminal en la raíz y omite el primer comando. Si usas `Comilla-0.4.0-source.zip`, cambia el primer comando por `cd ~/Downloads/Comilla-0.4.0`.

El instalador descarga el modelo de inglés y firma la aplicación en el Mac. Para probar el español, ejecuta `Scripts/install.sh beta` en su lugar. Si Google Drive limita la descarga, consulta la [guía del modelo beta](docs/models.md#spanish-beta). Mantén una sola copia activa.

## Privacidad y licencia

Después de descargar el modelo, Comilla funciona sin conexión. Procesa el vídeo en la memoria del Mac. No guarda vídeos. Tampoco guarda un historial de dictados salvo que actives **Settings… → Record history**, que viene desactivado. El historial contiene el texto reconocido, el identificador de la aplicación de destino, tiempos y contadores locales en `~/Library/Application Support/Comilla`, nunca vídeo. El botón **Reset…** lo borra todo. Guarda los ajustes y las frases en las preferencias locales. Accesibilidad permite leer el campo activo y la selección. Comilla comprueba el foco antes de escribir y evita los campos de contraseña. El destino decide qué hacer con el texto que recibe.

El código original usa la [licencia MIT](LICENSE). Los modelos y las bibliotecas tienen [condiciones propias](docs/models.md). Consulta la [guía de uso y actualización](docs/guide.md) y la [guía de contribución](CONTRIBUTING.md) en inglés.
