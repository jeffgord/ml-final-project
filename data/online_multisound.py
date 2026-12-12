"""Mix fresh TACOS splices into full contrastive batches at a fixed update budget."""
import random

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from data.clotho import CLIP_SECONDS
from data.tacos_multisound import MultisoundSampler
from models.passt import SAMPLE_RATE


class OnlineCaptions(Dataset):
    def __init__(self, sampler, seeds, clip_offset):
        self.sampler = sampler
        self.seeds = seeds
        self.clip_offset = clip_offset

    def __len__(self):
        return 5 * len(self.seeds)

    def __getitem__(self, index):
        clip, caption = divmod(index, 5)
        # Resetting this local RNG reconstructs the same splice and five texts for
        # all views of this clip, independently of loader order.
        wave, texts, _ = self.sampler.sample(random.Random(self.seeds[clip]))
        n = CLIP_SECONDS * SAMPLE_RATE
        padded = torch.zeros(n)
        padded[:len(wave)] = torch.from_numpy(wave)
        return dict(audio=padded, audio_length=len(wave)/n, caption=texts[caption],
                    clip=self.clip_offset + clip, caption_idx=-1)


class OnlineMix:
    def __init__(self, tacos, per_batch, seed, clip_offset):
        self.sampler = MultisoundSampler(tacos)
        self.per_batch = per_batch
        self.seed = seed
        self.clip_offset = clip_offset

    def loader(self, real, epoch, batch_size):
        steps = len(real) // batch_size
        slots = steps * self.per_batch
        clips = (slots + 4) // 5
        rng = random.Random(f'{self.seed}:{epoch}')
        synthetic = OnlineCaptions(self.sampler, [rng.getrandbits(128) for _ in range(clips)],
                                   self.clip_offset + (epoch - 1) * clips)
        n_real = batch_size - self.per_batch
        real_indices = rng.sample(range(len(real)), steps * n_real)
        synthetic_indices = rng.sample(range(len(synthetic)), slots)
        batches = []
        for i in range(steps):
            batch = real_indices[i*n_real:(i+1)*n_real]
            batch.extend(len(real) + j for j in synthetic_indices[i*self.per_batch:(i+1)*self.per_batch])
            rng.shuffle(batch)
            batches.append(batch)
        return DataLoader(ConcatDataset([real, synthetic]), batch_sampler=batches)
