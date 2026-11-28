use std::ops::{Index, IndexMut};

/// A 2D grid stored as a flat `Vec<T>` in row-major order.
///
/// This is the primary data structure for QR modules, noise frames,
/// and accumulated signal buffers. No external dependencies.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid<T> {
    data: Vec<T>,
    width: usize,
    height: usize,
}

impl<T: Clone + Default> Grid<T> {
    /// Create a grid filled with `T::default()`.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            data: vec![T::default(); width * height],
            width,
            height,
        }
    }

    /// Create a square grid filled with `T::default()`.
    pub fn square(size: usize) -> Self {
        Self::new(size, size)
    }
}

impl<T: Clone> Grid<T> {
    /// Create a grid filled with the given value.
    pub fn filled(width: usize, height: usize, value: T) -> Self {
        Self {
            data: vec![value; width * height],
            width,
            height,
        }
    }

    /// Create a grid from a flat vec. Panics if `data.len() != width * height`.
    pub fn from_vec(data: Vec<T>, width: usize, height: usize) -> Self {
        assert_eq!(
            data.len(),
            width * height,
            "data length {} does not match {}x{}",
            data.len(),
            width,
            height
        );
        Self {
            data,
            width,
            height,
        }
    }

    /// Create a grid from row-major nested slices.
    pub fn from_rows(rows: &[&[T]]) -> Self {
        let height = rows.len();
        assert!(height > 0, "must have at least one row");
        let width = rows[0].len();
        assert!(
            rows.iter().all(|r| r.len() == width),
            "all rows must have equal length"
        );
        let data: Vec<T> = rows.iter().flat_map(|r| r.iter().cloned()).collect();
        Self {
            data,
            width,
            height,
        }
    }
}

impl<T> Grid<T> {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Flat data in row-major order.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Mutable flat data in row-major order.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consume the grid and return the underlying vec.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Get a reference to the element at (row, col). Returns `None` if out of bounds.
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        if row < self.height && col < self.width {
            Some(&self.data[row * self.width + col])
        } else {
            None
        }
    }

    /// Get a mutable reference to the element at (row, col). Returns `None` if out of bounds.
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        if row < self.height && col < self.width {
            Some(&mut self.data[row * self.width + col])
        } else {
            None
        }
    }

    /// Apply a function to every element, producing a new grid.
    pub fn map<U>(&self, f: impl Fn(&T) -> U) -> Grid<U> {
        Grid {
            data: self.data.iter().map(f).collect(),
            width: self.width,
            height: self.height,
        }
    }

    /// Combine two grids element-wise. Panics if dimensions differ.
    pub fn zip_with<U, V>(&self, other: &Grid<U>, f: impl Fn(&T, &U) -> V) -> Grid<V> {
        assert_eq!(self.width, other.width, "width mismatch in zip_with");
        assert_eq!(self.height, other.height, "height mismatch in zip_with");
        Grid {
            data: self
                .data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| f(a, b))
                .collect(),
            width: self.width,
            height: self.height,
        }
    }

    /// Iterate over all elements with their (row, col) coordinates.
    pub fn iter_coords(&self) -> impl Iterator<Item = (usize, usize, &T)> {
        self.data
            .iter()
            .enumerate()
            .map(move |(i, v)| (i / self.width, i % self.width, v))
    }

    /// Get a row as a slice.
    pub fn row(&self, r: usize) -> &[T] {
        let start = r * self.width;
        &self.data[start..start + self.width]
    }
}

impl<T> Index<(usize, usize)> for Grid<T> {
    type Output = T;

    fn index(&self, (row, col): (usize, usize)) -> &T {
        &self.data[row * self.width + col]
    }
}

impl<T> IndexMut<(usize, usize)> for Grid<T> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut T {
        &mut self.data[row * self.width + col]
    }
}

/// Accumulate a sequence of grids by summing element-wise into a target type.
///
/// This is the core operation for all analog/signed/binary codecs:
/// sum many noise frames to reveal the hidden signal.
pub fn accumulate_i16(frames: &[Grid<i8>]) -> Grid<i16> {
    assert!(!frames.is_empty(), "cannot accumulate zero frames");
    let width = frames[0].width();
    let height = frames[0].height();
    let mut acc = Grid::<i16>::new(width, height);
    for frame in frames {
        assert_eq!(frame.width(), width, "frame width mismatch");
        assert_eq!(frame.height(), height, "frame height mismatch");
        for (a, b) in acc.data_mut().iter_mut().zip(frame.data().iter()) {
            *a += *b as i16;
        }
    }
    acc
}

/// Accumulate float32 grids by element-wise summation.
pub fn accumulate_f32(frames: &[Grid<f32>]) -> Grid<f32> {
    assert!(!frames.is_empty(), "cannot accumulate zero frames");
    let width = frames[0].width();
    let height = frames[0].height();
    let mut acc = Grid::<f32>::new(width, height);
    for frame in frames {
        assert_eq!(frame.width(), width, "frame width mismatch");
        assert_eq!(frame.height(), height, "frame height mismatch");
        for (a, b) in acc.data_mut().iter_mut().zip(frame.data().iter()) {
            *a += *b;
        }
    }
    acc
}
