//! Conservative interval arithmetic for SDF tape bounds.
//!
//! Every operation returns an interval that contains the result for every
//! input in the operand intervals. This is intentionally conservative: a
//! pruner may keep more than necessary, but must never cull a brick that can
//! contain a surface.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

#[allow(clippy::should_implement_trait)]
impl Interval {
    pub fn new(lo: f64, hi: f64) -> Self {
        assert!(lo <= hi, "invalid interval [{lo}, {hi}]");
        Self { lo, hi }
    }

    pub fn point(value: f64) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }

    pub fn infinite() -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
        }
    }

    pub fn is_finite(&self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }

    pub fn contains_zero(&self) -> bool {
        self.lo <= 0.0 && self.hi >= 0.0
    }

    pub fn is_positive(&self) -> bool {
        self.lo > 0.0
    }

    pub fn is_negative(&self) -> bool {
        self.hi < 0.0
    }

    pub fn contains(&self, value: f64) -> bool {
        value >= self.lo && value <= self.hi
    }

    pub fn add(self, other: Self) -> Self {
        Self::new(self.lo + other.lo, self.hi + other.hi)
    }

    pub fn sub(self, other: Self) -> Self {
        Self::new(self.lo - other.hi, self.hi - other.lo)
    }

    pub fn neg(self) -> Self {
        Self::new(-self.hi, -self.lo)
    }

    pub fn mul(self, other: Self) -> Self {
        let values = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ];
        if values.iter().any(|v| v.is_nan()) {
            return Self::infinite();
        }
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self::new(lo, hi)
    }

    pub fn div(self, other: Self) -> Self {
        if other.contains_zero() {
            return Self::infinite();
        }
        self.mul(Self::new(other.hi.recip(), other.lo.recip()))
    }

    pub fn abs(self) -> Self {
        if self.contains_zero() {
            Self::new(0.0, self.lo.abs().max(self.hi.abs()))
        } else {
            let a = self.lo.abs();
            let b = self.hi.abs();
            Self::new(a.min(b), a.max(b))
        }
    }

    pub fn sqrt(self) -> Self {
        if self.hi < 0.0 {
            return Self::point(0.0);
        }
        Self::new(self.lo.max(0.0).sqrt(), self.hi.max(0.0).sqrt())
    }

    pub fn square(self) -> Self {
        if self.contains_zero() {
            Self::new(0.0, self.lo.abs().max(self.hi.abs()).powi(2))
        } else {
            let a = self.lo * self.lo;
            let b = self.hi * self.hi;
            Self::new(a.min(b), a.max(b))
        }
    }
}

impl std::ops::Add for Interval {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::add(self, rhs)
    }
}

impl std::ops::Sub for Interval {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::sub(self, rhs)
    }
}

impl std::ops::Mul for Interval {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::mul(self, rhs)
    }
}

impl std::ops::Div for Interval {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::div(self, rhs)
    }
}

impl std::ops::Neg for Interval {
    type Output = Self;
    fn neg(self) -> Self {
        Self::neg(self)
    }
}
