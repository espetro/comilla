# Using Comilla

[Install Comilla](../README.md#install) · [Guía en español](../README.es.md) · [Model downloads](models.md)

Click the smiling quotes in the Mac menu bar. Choose **Open Comilla** for the window or **Settings…** for shortcuts, permissions and [advanced model options](models.md#custom-english-model). Choose **Setup…** to repeat the guide.

If you cannot see the quotes, reopen Comilla from Applications. Check [System Settings → Menu Bar](https://support.apple.com/guide/mac-help/change-menu-bar-settings-mchlad96d366/mac).

<p align="center">
  <img src="images/typing.png" width="300" alt="The direct typing step explains Accessibility and offers practice without it.">
  <img src="images/practice.png" width="300" alt="The practice step shows the available shortcuts and a sentence to try.">
</p>

## Set up English

The disk image contains the app and its native recognition engine. On first launch, click **Download English · 1 GB** once. Keep the Mac online until preparation ends. Comilla downloads, verifies and installs the files under `~/Library/Application Support/Comilla/Models/english-v1`. The camera stays off. Setup continues automatically.

<p align="center"><img src="images/model.png" width="300" alt="The English setup screen shows the download size, terms and camera status."></p>

If the download fails, check your connection and free space. Click **Try again**. If you cancel, you can start again later. A [source installation](../README.md#build-from-source) downloads the model at build time and skips this step.

## Set up the camera

1. The Mac release uses English. Only the [Spanish beta](models.md#spanish-beta) has a language switch.
2. Click **Continue to camera access**. Click **Allow** in the macOS prompt.
3. If you have already denied access, use **Open Camera Settings**. Turn on Comilla under **Privacy & Security → Camera**. If your Mac restricts camera use, check Screen Time or contact your administrator.

You can try Comilla with just the camera. Click **Try in Comilla without direct typing** on the next screen. Later, click **Preview** to try again. Click **Stop preview** to finish.

## Type in other apps

Accessibility lets Comilla read the active field and enter text. Grant this permission only to a copy you trust.

1. Click **Open Accessibility Settings**. You can also go to **System Settings → Privacy & Security → Accessibility**.
2. Turn on **Comilla**. If it is missing, click **+** and choose the installed Comilla app.
3. Return to Comilla. Use **Check access again** if needed.
4. Click **Done** to type in another app. **Practice in Comilla** keeps the result in the window.

If you skipped setup, choose **Enable direct typing** in the window or **Enable** in the floating bar. If you already have text, choose **Return to my text** when available.

### The switch is on but typing is off

macOS can keep a permission for a [previous local signature](https://developer.apple.com/documentation/technotes/tn3127-inside-code-signing-requirements). This can happen when you rebuild or rename the app.

1. Click **Already on or can’t find Comilla?** in setup. Click **Show Comilla in Finder** to locate the running copy.
2. In **Accessibility**, select only the outdated **Comilla** or **Silent Prompt** entry. Click **−**.
3. Click **+**. Choose the installed copy in `/Applications` or `~/Applications`. Turn on its switch.
4. Return to the app. Check for **Start dictation** or **Insert in a field…**.

Apple explains [Accessibility access](https://support.apple.com/guide/mac-help/allow-accessibility-apps-to-access-your-mac-mh43185/mac) and [camera access](https://support.apple.com/guide/mac-help/control-access-to-the-camera-on-mac-mchlf6d108da/mac). You can turn either permission off in the same settings.

## Dictate

1. Click a field or an Orca prompt. Put the cursor where you want the text. The first update replaces selected text in a supported field.
2. Press **Ctrl P** or **⌘P**, or the shortcuts you chose in **Settings…**. Wait for the lip preview.
3. Face the camera in good light. Keep other faces out of view. Mouth a short sentence at a natural pace. Pause between sentences.
4. Keep the field and cursor in place while Comilla types. A terminal controls its own cursor. Check each update.
5. Press the shortcut again. Wait for the last words before you edit. Comilla never presses Return.

Leave both shortcuts on or turn either one off on the dashboard. Change the keys in **Settings…**. A letter, number or punctuation key needs Control, Option, Shift or Command. The two shortcuts cannot be the same. If registration fails, release the combination in the other app and click **Retry**.

Click the destination field first. Click the smiling quotes and choose **Start dictation**. To finish, choose **Stop dictation** from the same menu.

From the Comilla window, click **Start dictation**. Click the destination field. Click **Start** in the floating bar. Click **Stop** to finish.

## If words stay in Comilla

If focus changes, Comilla stops typing. It also checks the cursor in standard fields. Some editors do not support direct typing. Password fields and secure keyboard input block insertion.

1. Stop dictation. Keep the untyped text in Comilla.
2. You can edit the words in the Comilla window before they go into the field.
3. Click the destination field. Click **Insert** in the floating bar. You can also choose **Insert in a field…** from the menu bar.
4. If you start from the Comilla window, choose **Insert in a field…** first. Then click the field and **Insert** in the floating bar. Only the remaining words go into that field.

Click **Clear** to discard words that have not been typed. Text that already reached the field stays there. Click **×** while recording to cancel. The app ends a session after two minutes. It cancels if the camera disconnects or it cannot see a face for 12 seconds.

## Saved phrases

For repeated prompts, click **Saved phrases**. Enter one phrase per line. Use distinct phrases that take less than ten seconds to say. Spell out numbers. Click **Save** with **Match only these phrases** on.

Mouth one saved phrase. Pause for about a second before the next one. Comilla waits for the pause or the stop command to match a complete phrase. It types the saved spelling, capitalization and punctuation. It skips weak or close matches. It can still select the wrong phrase.

Each language has its own list of up to 50 phrases. Each phrase can have up to 160 characters. Turn off **Match only these phrases** to return to free dictation. Click **Clear** and **Save** to remove a list.

## History

Turn on **Settings… → Record history** to keep dictated text, app identifiers and counts on this Mac. It is off by default and never stores video. **Export dataset…** writes a local folder of text pairs you choose (`manifest.json` and `entries.jsonl`); nothing leaves the Mac. **Reset…** deletes the store.

## Update or remove Comilla

Keep any unsent text. Click the smiling quotes in the menu bar. Choose **Quit Comilla**. Closing the window leaves the app in the menu bar.

- **Disk image update** — Open the new DMG. Drag the app into the same Applications folder. Eject the image. Launch the installed copy. Recheck permissions.
- **Source update** — Run `Scripts/install.sh` from the new source folder. The installer checks the previous app and reuses matching model files. It prints a backup path inside `.build`. Move that backup to a safe place before you remove the build folder. Reopen Comilla and check both permissions.
- **Restore a source build** — Quit Comilla. Move the new app out of `~/Applications`. Move the backup there and remove the final `.backup` from its name. Recheck permissions.
- **Remove** — Clear saved phrases for each language first if you want to delete them. Quit Comilla. Turn off its permissions. Move the app to the Trash. Move `~/Library/Application Support/Comilla/Models` to the Trash to remove downloaded models and imported copies. A source folder can still contain models, build files and backups. Removing the app leaves its local preferences in place.
