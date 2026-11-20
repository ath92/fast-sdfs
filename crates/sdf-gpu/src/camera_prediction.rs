use std::time::Instant;

use sdf_core::Vec3;

const GUARD_M: f64 = 0.5;
const FILTER_S: f64 = 0.045;
const MAX_SAMPLE_GAP_S: f64 = 0.25;
const MAX_SPEED_M_S: f64 = 64.0;
const START_SPEED_M_S: f64 = 0.2;
const STOP_SPEED_M_S: f64 = 0.1;

pub(crate) struct CameraPrediction {
    pub(crate) lead_ms: f64,
    wall_origin: Instant,
    previous: Option<(Vec3, f64)>,
    velocity: Vec3,
}

impl CameraPrediction {
    pub(crate) fn new(lead_ms: f64) -> Self {
        Self {
            lead_ms,
            wall_origin: Instant::now(),
            previous: None,
            velocity: Vec3::ZERO,
        }
    }

    pub(crate) fn elapsed_s(&self) -> f64 {
        self.wall_origin.elapsed().as_secs_f64()
    }

    pub(crate) fn offset(&mut self, eye: Vec3, time_s: f64, max_lead_m: f64) -> Vec3 {
        if !eye.is_finite() || !time_s.is_finite() {
            self.previous = None;
            return self.clear_velocity();
        }
        let Some((previous_eye, previous_s)) = self.previous.replace((eye, time_s)) else {
            return self.clear_velocity();
        };
        let dt = time_s - previous_s;
        if dt <= 0.0 || dt > MAX_SAMPLE_GAP_S {
            return self.clear_velocity();
        }

        let velocity = (eye - previous_eye) / dt;
        let speed = velocity.length();
        let min_speed = if self.velocity == Vec3::ZERO {
            START_SPEED_M_S
        } else {
            STOP_SPEED_M_S
        };
        if !speed.is_finite() || speed < min_speed || speed > MAX_SPEED_M_S {
            return self.clear_velocity();
        }
        // Drop the stale heading at a reversal or sharp turn. Otherwise a
        // time-based filter avoids changing the response with frame cadence.
        self.velocity = if self.velocity.dot(velocity) <= 0.0 {
            velocity
        } else {
            self.velocity.lerp(velocity, 1.0 - (-dt / FILTER_S).exp())
        };
        let lead = (self.velocity.length() * (self.lead_ms / 1000.0) + GUARD_M).min(max_lead_m);
        self.velocity.normalize_or_zero() * lead
    }

    fn clear_velocity(&mut self) -> Vec3 {
        self.velocity = Vec3::ZERO;
        Vec3::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocity_lead_reverses_and_clears_on_stop() {
        let mut prediction = CameraPrediction::new(150.0);
        assert_eq!(prediction.offset(Vec3::ZERO, 0.0, 7.0), Vec3::ZERO);
        let outbound = prediction.offset(Vec3::X * 0.8, 0.1, 7.0);
        assert!((outbound - Vec3::X * 1.7).length() < 1e-12);
        let inbound = prediction.offset(Vec3::ZERO, 0.2, 7.0);
        assert!((inbound + Vec3::X * 1.7).length() < 1e-12);
        assert_eq!(prediction.offset(Vec3::ZERO, 0.3, 7.0), Vec3::ZERO);
    }

    #[test]
    fn velocity_lead_caps_the_offset_and_ignores_discontinuities() {
        let mut prediction = CameraPrediction::new(150.0);
        prediction.offset(Vec3::ZERO, 0.0, 2.0);
        assert_eq!(prediction.offset(Vec3::X * 3.2, 0.1, 2.0), Vec3::X * 2.0);
        assert_eq!(prediction.offset(Vec3::X * 100.0, 0.2, 2.0), Vec3::ZERO);
        assert_eq!(prediction.offset(Vec3::X * 101.0, 0.6, 2.0), Vec3::ZERO);
        assert_eq!(prediction.offset(Vec3::X * 101.0, 0.5, 2.0), Vec3::ZERO);
    }
}
