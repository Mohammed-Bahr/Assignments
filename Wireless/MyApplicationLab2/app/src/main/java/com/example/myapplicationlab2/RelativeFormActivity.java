package com.example.myapplicationlab2;

import android.os.Bundle;
import android.widget.Button;
import android.widget.EditText;
import android.widget.Toast;

import androidx.appcompat.app.ActionBar;
import androidx.appcompat.app.AppCompatActivity;

public class RelativeFormActivity extends AppCompatActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.layout_relative_form);

        ActionBar actionBar = getSupportActionBar();
        if (actionBar != null) {
            actionBar.setDisplayHomeAsUpEnabled(true);
            actionBar.setTitle("My Application Layout");
        }

        EditText entry = findViewById(R.id.entry);
        Button okButton = findViewById(R.id.ok);
        Button cancelButton = findViewById(R.id.cancel);

        okButton.setOnClickListener(v -> {
            String url = entry.getText().toString().trim();
            if (url.isEmpty()) {
                Toast.makeText(this, "Please enter a URL", Toast.LENGTH_SHORT).show();
            } else {
                Toast.makeText(this, "URL: " + url, Toast.LENGTH_SHORT).show();
            }
        });

        cancelButton.setOnClickListener(v -> {
            if (entry.getText().length() > 0) {
                entry.setText("");
                Toast.makeText(this, "Cleared", Toast.LENGTH_SHORT).show();
            } else {
                finish();
            }
        });
    }
}
