> Grow when required network (GWR; Marsland, Shapiro and Nehmzow 2002). A node is inserted as soon as the winner represents the current sample poorly, not at fixed intervals: when the activity a=exp(-|x-w_s_1|) is below…

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vq.GrowWhenRequired.html

# graphclust.vq.GrowWhenRequired

classgraphclust.vq.GrowWhenRequired(***, *activity_threshold=0.9*, *habituation_threshold=0.1*, *eps_b=0.1*, *eps_n=0.01*, *tau_b=0.3*, *tau_n=0.1*, *max_age=50*, *max_nodes=500*, *n_epochs=5*, *init='sample'*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/vq.html#GrowWhenRequired)

Bases: [`BaseTopologyLearner`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vq.BaseTopologyLearner.html#graphclust.vq.BaseTopologyLearner)

Grow when required network (GWR; Marsland, Shapiro and Nehmzow 2002).

A node is inserted as soon as the winner represents the current sample poorly, not at fixed intervals: when the activity $a=\exp(-\|\mathbf{x}-\mathbf{w}_{s_1}\|)$ is below `activity_threshold` and the winner has already been trained (its habituation $h_{s_1}$ has dropped below `habituation_threshold`), a new node is placed at $(\mathbf{w}_{s_1}+\mathbf{x})/2$ and linked to $s_1$ and $s_2$. Otherwise the winner and its neighbors move towards the sample with steps proportional to their habituation, which decays towards zero with use. Edges age as in GNG. GWR reacts quickly to new regions of the input space, which makes it popular for streaming data and robotics.

`activity_threshold` refers to data scaled to roughly unit range.
