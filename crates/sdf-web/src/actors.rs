use sdf_core::{Camera, Vec3};
use sdf_gpu::{MAX_SPHERE_ACTORS, SphereActor};
use web_time::Instant;

const SAMPLE_HZ: f64 = 60.0;

/// A deterministic pose source anchored to the current camera, so the demo
/// actors stay in view as it moves.
pub(crate) struct ActorDemo {
    count: usize,
    started: Instant,
    presented: [SphereActor; MAX_SPHERE_ACTORS],
    presented_count: usize,
}

pub(crate) struct ActorFrame {
    pub sequence: u64,
    sampled_at: Instant,
    spheres: [SphereActor; MAX_SPHERE_ACTORS],
    count: usize,
}

impl ActorDemo {
    pub fn from_query(now: Instant) -> Option<Self> {
        let count = crate::input::query_param("actors")?.parse().ok()?;
        (1..=MAX_SPHERE_ACTORS).contains(&count).then_some(Self {
            count,
            started: now,
            presented: [SphereActor {
                center: Vec3::ZERO,
                radius: 0.0,
            }; MAX_SPHERE_ACTORS],
            presented_count: 0,
        })
    }

    pub fn reset(&mut self, now: Instant) {
        self.started = now;
        self.presented_count = 0;
    }

    pub fn sample(&self, camera: Camera, now: Instant) -> ActorFrame {
        let elapsed = now.saturating_duration_since(self.started).as_secs_f64();
        let sequence = (elapsed * SAMPLE_HZ).floor() as u64;
        let time = sequence as f64 / SAMPLE_HZ;
        let sampled_at = self.started + std::time::Duration::from_secs_f64(time);
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let origin = camera.eye + forward * 11.0;
        let mut spheres = self.presented;
        let columns = self.count.min(4);
        let rows = self.count.div_ceil(columns);
        for (index, sphere) in spheres[..self.count].iter_mut().enumerate() {
            let phase = time * 1.6 + index as f64 * 2.4;
            let x = (index % columns) as f64 - (columns - 1) as f64 * 0.5;
            let y = (index / columns) as f64 - (rows - 1) as f64 * 0.5;
            *sphere = SphereActor {
                center: origin
                    + right * (x * 1.8 + phase.sin() * 0.42)
                    + up * (y * 1.12 + phase.cos() * 0.28)
                    + forward * (phase.cos() * 0.50),
                radius: 0.40,
            };
        }
        ActorFrame {
            sequence,
            sampled_at,
            spheres,
            count: self.count,
        }
    }

    pub fn note_presented(&mut self, frame: ActorFrame) {
        self.presented = frame.spheres;
        self.presented_count = frame.count;
    }

    pub fn nearest_presented(&self, ray: &sdf_core::Ray) -> Option<f64> {
        self.presented[..self.presented_count]
            .iter()
            .filter_map(|sphere| sphere.intersect(ray))
            .min_by(f64::total_cmp)
    }
}

impl ActorFrame {
    pub fn spheres(&self) -> &[SphereActor] {
        &self.spheres[..self.count]
    }

    pub fn age_ms(&self, now: Instant) -> f64 {
        now.saturating_duration_since(self.sampled_at).as_secs_f64() * 1000.0
    }
}
