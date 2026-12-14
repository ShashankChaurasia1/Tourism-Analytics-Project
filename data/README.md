# Tourism data

`Tourism_Consolidated.csv` is the generated application dataset. It was built
from the nine original Excel workbooks and contains 52,930 validated
transactions. The app reads this CSV at startup.

To build the app dataset:

1. Create `data/raw/`.
2. Put `Transaction.xlsx`, `User.xlsx`, `City.xlsx`, `Region.xlsx`,
   `Continent.xlsx`, `Country.xlsx`, `Type.xlsx`, `Mode.xlsx`, and
   `Updated_Item.xlsx` in that folder.
3. From the project root run:

   ```bash
   python -m utils.build_dataset
   ```

The resulting `Tourism_Consolidated.csv` is written into this folder. The raw workbooks are not needed at runtime and should not be committed unless
you have permission to publish them.
