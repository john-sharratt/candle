//! Creates the gallery arena for one device, over the version-2 signature's
//! three signed layers.
//!
//! Each page is one slot of the device's own slot arenas, sized by the layers it
//! holds. A zero page, claimed on first need and never evicted, is what a
//! (page, layer) entry points at when the page does not hold that layer, so a
//! scan reads a valid address rather than nothing. The arena reports its device
//! for the scan kernels that read its pages.

use super::*;

impl GalleryArena {
    /// A gallery arena on `device`.
    pub fn new(device: &Device) -> Result<Self> {
        let Device::Cuda(cuda) = device else {
            candle::bail!("gallery arena requires a CUDA device");
        };
        let (_, total) = cuda.mem_get_info()?;
        Self::sized_for(device, total as u64)
    }

    /// [`Self::new`] on a card of `total` bytes: the share its scan indices
    /// may hold ([`index_cache_budget`]) and whether a preload fills it
    /// ([`preloads_on`]) are both that card's.
    pub fn sized_for(device: &Device, total: u64) -> Result<Self> {
        if !matches!(device, Device::Cuda(_)) {
            candle::bail!("gallery arena requires a CUDA device");
        }
        Ok(Self {
            residency: Mutex::new(HashMap::new()),
            lru_clock: AtomicU64::new(0),
            residency_gen: AtomicU64::new(0),
            next_run_id: AtomicU64::new(0),
            keep_within_ns: AtomicU64::new(u64::MAX),
            upload_us_per_byte: AtomicU64::new(0),
            index_cache: Mutex::new(HashMap::new()),
            indexes: ArcSwap::default(),
            changes: AtomicU64::new(0),
            born: Instant::now(),
            zero_page: Mutex::new(None),
            dedup: Dedup::new(),
            index_cache_bytes: index_cache_budget(total),
            preloads: preloads_on(total),
            device: device.clone(),
        })
    }

    /// Whether a startup preload fills this arena — only on a card of
    /// [`eviction::PRELOAD_MIN_CARD`] or more ([`eviction::preloads_on`]).
    #[inline]
    pub fn preloads(&self) -> bool {
        self.preloads
    }

    /// Every signed layer of this arena's signatures.
    #[inline]
    pub fn all_groups(&self) -> GroupSet {
        GroupSet::all(SIG_LAYERS)
    }

    /// Bytes of one page holding `groups`.
    #[inline]
    pub(super) fn page_bytes_for(&self, groups: GroupSet) -> u64 {
        (page_words(groups) * std::mem::size_of::<u64>()) as u64
    }

    /// Bytes of the pages `rt` holds, its K pages included.
    pub(super) fn run_bytes(&self, rt: &ResidentTurn) -> u64 {
        let k = rt
            .k_run
            .as_ref()
            .map_or(0, |k| k.slots.len() as u64 * k_page_bytes(K_HEADS) as u64);
        pages_for(rt.mask.kept()) as u64 * self.page_bytes_for(rt.groups) + k
    }

    /// The device address of the arena's zero page, claimed and written on
    /// first use — one group wide, which is all a (page, group) entry reads.
    pub(in super::super) fn zero_page_addr(&self) -> Result<u64> {
        let mut zero = self.zero_page.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = zero.as_ref() {
            return Ok(slot.ptr());
        }
        let one = GroupSet::default().with(0);
        let slots = claim_arena_slots(
            &self.device,
            SlotTenant::Gallery,
            self.page_bytes_for(one) as usize,
            1,
        )?;
        let words = slots[0].stride() / std::mem::size_of::<u64>();
        page_io::write_pages(&self.device, &slots, &vec![0u64; words])?;
        let addr = slots[0].ptr();
        *zero = slots.into_iter().next();
        Ok(addr)
    }

    /// The CUDA device the arena's slabs live on.
    #[inline]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Signed layers per signature: the arena's groups.
    #[inline]
    pub fn n_groups(&self) -> usize {
        SIG_LAYERS
    }
}
