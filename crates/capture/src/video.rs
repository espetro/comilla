//! A recorded file as a [`FrameSource`], decoded by the `ffmpeg` and `ffprobe` executables.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

use anyhow::{bail, ensure, Context, Result};

use crate::{FrameSource, Image};

pub struct VideoFile {
    child: Child,
    stdout: BufReader<ChildStdout>,
    times: std::vec::IntoIter<f64>,
}

impl VideoFile {
    pub fn open(path: &Path) -> Result<Self> {
        let probe = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
            .args(["frame=best_effort_timestamp_time", "-of", "csv=p=0"])
            .arg(path)
            .output()
            .context("run ffprobe")?;
        ensure!(
            probe.status.success(),
            "ffprobe: {}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let times = String::from_utf8_lossy(&probe.stdout)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split(',').next().unwrap_or_default().trim().parse())
            .collect::<Result<Vec<f64>, _>>()
            .context("parse frame times")?;
        // PPM carries its own size, so rotation metadata applied by ffmpeg is handled.
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24"])
            .args(["-c:v", "ppm", "-f", "image2pipe", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .context("run ffmpeg")?;
        let stdout = BufReader::new(child.stdout.take().context("ffmpeg stdout")?);
        Ok(Self {
            child,
            stdout,
            times: times.into_iter(),
        })
    }

    fn header_line(&mut self) -> Result<String> {
        let mut line = String::new();
        self.stdout.read_line(&mut line)?;
        Ok(line.trim().to_owned())
    }
}

impl FrameSource for VideoFile {
    fn next_frame(&mut self) -> Result<Option<(f64, Image)>> {
        let magic = self.header_line()?;
        if magic.is_empty() {
            let status = self.child.wait()?;
            ensure!(status.success(), "ffmpeg exited with {status}");
            return Ok(None);
        }
        ensure!(magic == "P6", "unexpected ffmpeg output {magic:?}");
        let size = self.header_line()?;
        let Some((width, height)) = size.split_once(' ') else {
            bail!("bad PPM size {size:?}")
        };
        let (width, height): (usize, usize) = (width.parse()?, height.parse()?);
        ensure!(self.header_line()? == "255", "unexpected PPM depth");
        let mut rgb = vec![0; width * height * 3];
        self.stdout.read_exact(&mut rgb)?;
        let time = self
            .times
            .next()
            .context("ffmpeg produced more frames than ffprobe listed")?;
        Ok(Some((time, Image::from_rgb(width, height, rgb))))
    }
}

impl Drop for VideoFile {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
