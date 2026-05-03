import pypar
import torchaudio
from pathlib import Path
import pickle

class DataSet():
    def __init__(self, name, sr):
        self.name = name
        self.sr = sr
        self.raw_data = [] # (audio, textgrid) pair
        self.train_data = [] # (MFCC, phoneme) pair

    def load_dataset(self):
        raise NotImplementedError

    def load_processed_data(self, filename):
        with open(filename, 'rb') as f:
            self.train_data = pickle.load(f)

    def preprocess(self, n_fft=2048, frame_size=2048, hop_length=512, filename=None):
        if not self.raw_data:
            raise ValueError("Dataset has not been loaded yet!")
        for i, rawdata in enumerate(self.raw_data):
            print(f'Processing data {i+1}...')
            transform = torchaudio.transforms.MFCC(
                    sample_rate = self.sr,
                    n_mfcc = 40,
                    melkwargs = {"n_fft": n_fft, "win_length": frame_size, "hop_length": hop_length}
                    )
            full_audio = transform(rawdata[0])
            phons = []
            data_p = rawdata[1]
            for j in range(rawdata[0].shape[1]):
                while len(data_p) and (data_p[0]._end <= (frame_size // 2 + hop_length * j)/self.sr):
                    del data_p[0]
                if not len(data_p):
                    break
                phon = data_p[0].phoneme if data_p[0]._start <= (frame_size // 2 + hop_length * j)/self.sr else '<SIL>'
                if phon[:6] == '<LAUGH' or phon == "<VOCNOISE>" or phon == '<NOISE>' or phon[:2] == '<I':
                    phon = '<NOISE>'
                    continue
                elif phon == "<PRIVATE.INFO>":
                    phon = '<SIL>'
            self.train_data.append((full_audio, phons))
        if filename:
            with open(filename, 'wb') as f:
                pickle.dump(self.train_data, f)

        print('Data preprocess complete!')

class SeoulCorpusDataSet(DataSet):
    def __init__(self, name='SeoulCorpus'):
        super().__init__(name, 22050)

    def load_dataset(self):
        self.raw_data = []

        dir_path = Path(f"../dataset/{self.name.lower()}")
        if not dir_path.is_dir():
            raise FileNotFoundError("Cannot find seoulcorpus in dataset!")
        
        sound_path, label_path = dir_path / "sound", dir_path / "label"
        sound_files = sorted([f for f in sound_path.iterdir() if f.is_file()], key=lambda x: x.name)
        label_files = sorted([f for f in label_path.iterdir() if f.is_file()], key=lambda x: x.name)
        assert len(sound_files) == len(label_files), "File count mismatch!"

        for i in range(len(sound_files)):
            audio, sr = torchaudio.load_with_torchcodec(sound_files[i])
            assert sr == self.sr, "Sample rate mismatch!"
            textgrid = pypar.Alignment(label_files[i])
            self.raw_data.append((audio, textgrid.phonemes()))
        print('Load complete!')
        
class SeoulCorpusOneManDataset(SeoulCorpusDataSet):
    def __init__(self):
        super().__init__('SeoulCorpus-OneMan')

if __name__=="__main__": # test
    sc = SeoulCorpusDataSet()
    sc.load_dataset()
    sc.preprocess(filename="seoulcorpus-nonoise.pkl")
