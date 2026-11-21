"""Train a richer visual temporal prototype on train/validation ONLY."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from lipread.common import write_json, activity_resample
from lipread.research_model import build_research_model, normalize_video, augment_video


def load_raw(dataset, manifest, split):
    rows=[r for r in manifest['records'] if r['split']==split]
    if not rows:raise ValueError(f"Missing {split}")
    frames=[]
    config=manifest['config']
    for row in rows:
        with np.load(dataset/row['sequence'],allow_pickle=False) as f:
            x=f['frames']
            expected=(config['sequence_frames'],config['image_height'],config['image_width'])
            if x.shape!=expected or x.dtype!=np.uint8:raise ValueError('Invalid sequence shape/dtype')
            if config.get('input_temporal_policy')=='visual_activity':x=activity_resample(x)
            frames.append(x[...,None])
    return np.stack(frames),np.array([manifest['labels'].index(r['label']) for r in rows]),rows


def make_data(x,y,batch,training=False,augment_enabled=True):
    ds=tf.data.Dataset.from_tensor_slices((x,y))
    if training:ds=ds.shuffle(len(x),seed=42,reshuffle_each_iteration=True)
    ds=ds.map(lambda a,b: (augment_video(a) if training and augment_enabled else normalize_video(a),b),num_parallel_calls=2)
    return ds.batch(batch).prefetch(1)


def initialize_linear_probe(model, train_data, validation_data, y):
    """Fit a regularized new classifier on TRAIN embeddings only."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    encoder=tf.keras.Model(model.inputs,model.get_layer('word_classifier').input)
    features=encoder.predict(train_data,verbose=0)
    validation_features=encoder.predict(validation_data,verbose=0)
    scaler=StandardScaler().fit(features)
    scaler.scale_=np.maximum(scaler.scale_,.05)
    classifier=LogisticRegression(C=1.,max_iter=2000,random_state=42).fit(scaler.transform(features),y)
    if not np.array_equal(classifier.classes_,np.arange(len(classifier.classes_))):
        raise ValueError('Classifier has missing training classes')
    kernel=classifier.coef_.T/scaler.scale_[:,None]
    bias=classifier.intercept_-(scaler.mean_/scaler.scale_)@classifier.coef_.T
    model.get_layer('word_classifier').set_weights([kernel.astype(np.float32),bias.astype(np.float32)])
    expected=classifier.predict_proba(scaler.transform(validation_features))
    actual=model.predict(validation_data,verbose=0)
    if np.max(np.abs(actual-expected))>1e-4:raise ValueError('Linear probe export differs from fitted classifier')
    return {'C':1.,'feature_scale_floor':.05,'fit_split':'train only','training_accuracy':float(classifier.score(scaler.transform(features),y)),
            'validation_scores':actual}


class BestValidation(tf.keras.callbacks.Callback):
    """Select by validation accuracy, then validation loss for ties; never test."""
    def __init__(self, output, patience=25):
        super().__init__();self.output=output;self.patience=patience
        self.best=(-1.,float('-inf'));self.wait=0;self.epoch=0;self.total_epochs=0

    def on_epoch_end(self, epoch, logs=None):
        logs=logs or {};self.total_epochs+=1
        logs['global_epoch']=self.total_epochs
        score=(float(logs['val_accuracy']),-float(logs['val_loss']))
        if score>self.best:
            self.best=score;self.wait=0;self.epoch=self.total_epochs
            self.model.save_weights(self.output/'best.weights.h5')
        else:self.wait+=1
        if self.wait>=self.patience:self.model.stop_training=True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pretrained',type=Path);p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--transfer-scope',choices=['frame','backbone','all'],default='frame')
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--patience',type=int,default=25)
    p.add_argument('--learning-rate',type=float,default=.0003)
    p.add_argument('--warmup-epochs',type=int,default=5)
    p.add_argument('--linear-probe',action='store_true',help='Initialize new head with train-only regularized logistic regression')
    p.add_argument('--regularization',choices=['standard','light'],default='standard')
    p.add_argument('--augmentation',choices=['coherent','none'],default='coherent')
    a=p.parse_args()
    if min(a.epochs,a.batch_size,a.patience)<=0 or a.learning_rate<=0:p.error('Training settings must be positive')
    if a.warmup_epochs<0:p.error('Warmup epochs cannot be negative')
    if a.linear_probe and not a.pretrained:p.error('Linear probe requires a pretrained backbone')
    if a.output.exists():p.error('Use a new output directory to preserve previous results')
    tf.keras.utils.set_random_seed(42)
    # Keep CPU resource usage bounded while the user's other apps remain open.
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    manifest_path=a.dataset/'manifest.json';manifest=json.loads(manifest_path.read_text())
    if (manifest['config'].get('input_layout')!='time_height_width_channel'
            or manifest['config'].get('input_normalization')!='sequence_standardize'):
        p.error('Research training requires the rich layout and sequence_standardize normalization')
    x,y,rows=load_raw(a.dataset,manifest,'train');xv,yv,rv=load_raw(a.dataset,manifest,'validation')
    model=build_research_model(manifest['config'],len(manifest['labels']),a.regularization)
    transfer=None
    if a.pretrained:
        old=tf.keras.models.load_model(a.pretrained/'model.keras',compile=False)
        if a.transfer_scope=='all':
            source_metadata=json.loads((a.pretrained/'metadata.json').read_text())
            if source_metadata['labels']!=manifest['labels']:raise ValueError('Whole-model transfer requires identical labels')
            model.set_weights(old.get_weights())
        elif a.transfer_scope=='frame':
            model.get_layer('frame_encoder').set_weights(old.get_layer('frame_encoder').get_weights())
        else:
            if len(model.layers)!=len(old.layers):raise ValueError('Pretrained architecture differs')
            for target,source in zip(model.layers[:-1],old.layers[:-1]):
                if type(target)!=type(source):raise ValueError('Pretrained layer type differs')
                target.set_weights(source.get_weights())
        transfer={'source_model_sha256':hashlib.sha256((a.pretrained/'model.keras').read_bytes()).hexdigest(),
                  'transferred':a.transfer_scope,
                  'classifier':('Same-label classifier retained for source-domain adaptation' if a.transfer_scope=='all' else 'New randomly initialized classifier; no old class mapping reused'),
                  'source_metadata':json.loads((a.pretrained/'metadata.json').read_text())['dataset_manifest_sha256']}
        del old
    a.output.mkdir(parents=True)
    train=make_data(x,y,a.batch_size,True,a.augmentation=='coherent');validation=make_data(xv,yv,a.batch_size)
    selector=BestValidation(a.output,a.patience)
    history=tf.keras.callbacks.CSVLogger(str(a.output/'history.csv'),append=True)
    started=time.perf_counter()
    probe=None
    if a.linear_probe:
        probe=initialize_linear_probe(model,make_data(x,y,a.batch_size),validation,y)
        initial_scores=probe.pop('validation_scores')
        initial_accuracy=float(np.mean(initial_scores.argmax(axis=1)==yv))
        initial_loss=float(-np.log(np.maximum(initial_scores[np.arange(len(yv)),yv],1e-8)).mean())
        probe.update(validation_accuracy=initial_accuracy,validation_loss=initial_loss)
        selector.best=(initial_accuracy,-initial_loss);model.save_weights(a.output/'best.weights.h5')
    if a.pretrained and a.warmup_epochs>0:
        if a.transfer_scope=='frame':model.get_layer('frame_encoder').trainable=False
        else:
            for layer in model.layers[:-1]:layer.trainable=False
        model.compile(optimizer=tf.keras.optimizers.Adam(.001,clipnorm=1.),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
        model.fit(train,validation_data=validation,epochs=a.warmup_epochs,callbacks=[selector,history],verbose=2)
        for layer in model.layers:layer.trainable=True
        selector.wait=0
    model.compile(optimizer=tf.keras.optimizers.Adam(a.learning_rate,clipnorm=1.),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    model.fit(train,validation_data=validation,epochs=a.epochs,callbacks=[selector,history],verbose=2)
    seconds=time.perf_counter()-started
    model.load_weights(a.output/'best.weights.h5')
    inference_model=build_research_model(manifest['config'],len(manifest['labels']),a.regularization)
    inference_model.set_weights(model.get_weights())
    inference_model.save(a.output/'model.keras')
    train_metrics=model.evaluate(make_data(x,y,a.batch_size),return_dict=True,verbose=0)
    val_metrics=model.evaluate(validation,return_dict=True,verbose=0)
    scores=model.predict(validation,verbose=0);pred=scores.argmax(axis=1)
    matrix=np.zeros((len(manifest['labels']),)*2,dtype=int)
    for actual,guess in zip(yv,pred):matrix[actual,guess]+=1
    write_json(a.output/'validation-results.json',{'accuracy':float(np.mean(pred==yv)),'attempts':len(yv),
        'labels':manifest['labels'],'confusion_counts_actual_rows':matrix.tolist(),
        'predictions':[{'attempt_id':r['attempt_id'],'actual':manifest['labels'][int(actual)],
                        'predicted':manifest['labels'][int(guess)],'confidence':float(s[guess])}
                       for r,actual,guess,s in zip(rv,yv,pred,scores)]})
    write_json(a.output/'metadata.json',{'config':manifest['config'],'labels':manifest['labels'],
        'architecture':model.name,'inference_backend':'keras','parameters':model.count_params(),
        'keras_bytes':(a.output/'model.keras').stat().st_size,
        'dataset_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'float_train':{k:float(v) for k,v in train_metrics.items()},
        'float_validation':{k:float(v) for k,v in val_metrics.items()},
        'training_seconds':seconds,'epochs_completed':selector.total_epochs,'selected_epoch':selector.epoch,
        'selection':'Validation accuracy, with validation loss as tie-breaker',
        'augmentation':('Train only: shared spatial shift, temporal speed/offset, coherent brightness/contrast' if a.augmentation=='coherent' else 'None (shuffle only)'),
        'regularization':a.regularization,
        'training':{'learning_rate':a.learning_rate,'batch_size':a.batch_size,'max_epochs':a.epochs,'patience':a.patience,
                    'warmup_epochs':a.warmup_epochs if a.pretrained else 0},
        'transfer':transfer,'linear_probe':probe,'tensorflow_devices':[d.name for d in tf.config.list_physical_devices()],
        'test_evaluated':False,'nicla_deployment_verified':False,'raspberry_pi_verified':False})
    print(f"Validation: {np.mean(pred==yv):.1%}; training time {seconds:.1f}s. No test scoring.")


if __name__=='__main__':main()
