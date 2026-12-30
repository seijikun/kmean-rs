use crate::memory::SupportedSimdArray;
use crate::{DistanceFunction, Primitive};
use std::simd::Simd;

pub struct HistogramDistance;

impl<T, const LANES: usize> DistanceFunction<T, LANES> for HistogramDistance
where
    T: Primitive,
    Simd<T, LANES>: SupportedSimdArray<T, LANES>,
{
    #[inline(always)]
    fn distance(&self, a: &[T], b: &[T]) -> T {
        let mut total = T::zero();
        let mut cdf_a = T::zero();
        let mut cdf_b = T::zero();
        for (x, y) in a.iter().zip(b.iter()) {
            cdf_a += x;
            cdf_b += y;
            total += (cdf_a - cdf_b).abs();
        }
        total
    }

    // Unless both histograms have the same total, every additional bin would add to the distance
    #[inline(always)]
    fn uses_padding(&self) -> bool { false }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KMeans, KMeansConfig};

    fn distance_to_centroid<const LANES: usize>() -> f64
    where
        Simd<f64, LANES>: SupportedSimdArray<f64, LANES>,
    {
        // Cumulative sums: 1, 1, 1 for the samples, and 0, 0, 2 for the centroid
        let kmean: KMeans<f64, LANES, _> = KMeans::new(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 2, 3, HistogramDistance);
        let first_distances = std::cell::Cell::new(0.0);
        let iteration_done = |s: &crate::KMeansState<f64>, _: usize, distsum: f64| {
            assert_eq!(s.centroid_distances[0], s.centroid_distances[1]);
            first_distances.set(distsum / 2.0);
        };
        let conf = KMeansConfig::build().iteration_done(&iteration_done).build();
        kmean.kmeans_lloyd(1, 1, KMeans::init_precomputed(vec![0.0, 0.0, 2.0]), &conf);
        first_distances.get()
    }

    #[test]
    fn distance_does_not_depend_on_lanes() {
        assert_eq!(distance_to_centroid::<1>(), 3.0);
        assert_eq!(distance_to_centroid::<2>(), 3.0);
        assert_eq!(distance_to_centroid::<4>(), 3.0);
        assert_eq!(distance_to_centroid::<8>(), 3.0);
    }
}
