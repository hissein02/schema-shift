# Data licence

## Spider 1.0

SchemaShift uses Spider 1.0, created by Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, Dongxu Wang, Zifan Li, James Ma, Irene Li, Qingning Yao, Shanelle Roman, Zilin Zhang and Dragomir Radev.

- Official website: https://yale-lily.github.io/spider
- Licence: [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)

Material in this repository that comes from Spider, including my modified versions of it, remains under CC BY-SA 4.0. The MIT licence in [LICENSE](LICENSE) is for my own code and does not apply to this material.

## How I use it

I use Spider to fine-tune a small language model for text-to-SQL, and to test how the models cope with changes to the database schema.

## What I changed

- **Split:** I made my own training and validation split, with no database in both. `data/splits/` lists the database IDs of each part.
- **Schemas:** `data/processed/robustness/` holds processed schemas for the 20 development databases.
- **Distractor tables:** some of those schemas have 3, 5 or 10 extra tables, taken from training databases.
- **Renamed tables:** in another version, table names are replaced with `t1`, `t2` and so on. Column names are unchanged.

## Where Spider material appears

- `data/processed/robustness/`: schemas, and the development questions with their reference SQL.
- `results/predictions/` and `results/evaluated/`: questions and reference SQL next to the model outputs.
- `notebooks/`: examples of schemas, questions, SQL and query results.

The original SQLite databases and the complete raw dataset are not in this repository. They can be downloaded from the official website.

Spider's own README says that the databases in `train_others.json` come from earlier datasets prepared by [Finegan-Dollak et al. (2018)](https://aclanthology.org/P18-1033/), and asks users to cite that work too. Some of my distractor tables come from these databases.

## Citation

```bibtex
@inproceedings{yu-etal-2018-spider,
    title = "{S}pider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-{SQL} Task",
    author = "Yu, Tao  and
      Zhang, Rui  and
      Yang, Kai  and
      Yasunaga, Michihiro  and
      Wang, Dongxu  and
      Li, Zifan  and
      Ma, James  and
      Li, Irene  and
      Yao, Qingning  and
      Roman, Shanelle  and
      Zhang, Zilin  and
      Radev, Dragomir",
    editor = "Riloff, Ellen  and
      Chiang, David  and
      Hockenmaier, Julia  and
      Tsujii, Jun{'}ichi",
    booktitle = "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing",
    month = oct # "-" # nov,
    year = "2018",
    address = "Brussels, Belgium",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/D18-1425/",
    doi = "10.18653/v1/D18-1425",
    pages = "3911--3921"
}
```
